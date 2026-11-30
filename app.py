"""Grievance Pulse: synthetic-first Hindi-English issue review demo."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.alerts import emerging_alerts
from src.analytics.clustering import cluster_confidence, form_clusters
from src.analytics.recommendations import suggestions
from src.analytics.root_causes import compare_factors, factor_explanation
from src.analytics.volume import rate_for_period
from src.db import (
    add_ingestion_batch, add_intervention, add_review, get_engine, has_synthetic, history_for,
    init_db, insert_grievance_rows, list_interventions, list_reviews, load_grievances,
    load_latest_analysis, reset_synthetic, resolve_database_url, save_analysis, update_intervention,
)
from src.ingest import is_personal_column, parse_csv_bytes, template_csv, validate_dataframe
from src.nlp.embeddings import MODEL_NAME, compute_similarity
from src.nlp.preprocess import prepare_text, redact_for_display

ROOT = Path(__file__).resolve().parent
DEMO_CSV = ROOT / "data" / "synthetic_demo.csv"
STATUSES = ["proposed", "in progress", "completed", "paused", "cancelled"]

st.set_page_config(page_title="Grievance Pulse", page_icon="📊", layout="wide")


def _get_secrets():
    try:
        return st.secrets
    except Exception:
        return {}


SECRETS = _get_secrets()
DB_URL = resolve_database_url(SECRETS)
ENGINE = init_db(get_engine(DB_URL))


def _setting(name: str, default):
    value = os.environ.get(name)
    if value is None:
        try:
            value = SECRETS.get(name)
        except Exception:
            value = None
    return default if value is None else value


def _to_bool(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


# Safe by default everywhere. Local SQLite upload mode requires an explicit opt-in;
# configured PostgreSQL always stays synthetic-only on this unauthenticated app.
PUBLIC_DEMO = True if not DB_URL.startswith("sqlite") else _to_bool(_setting("PUBLIC_DEMO_MODE", None), default=True)


def ensure_demo_seed() -> None:
    if has_synthetic(ENGINE) or not DEMO_CSV.exists():
        return
    try:
        source = pd.read_csv(DEMO_CSV, keep_default_na=False)
        rows, errors = validate_dataframe(source)
        if not errors.empty:
            st.error("The bundled synthetic seed file did not pass validation. See the project README for recovery steps.")
            return
        insert_grievance_rows(rows, source="synthetic", engine=ENGINE)
    except Exception as exc:
        st.error(f"Could not load the bundled synthetic demo data ({type(exc).__name__}).")


def _data_hash(frame: pd.DataFrame) -> str:
    if frame.empty:
        return hashlib.sha256(b"empty").hexdigest()
    columns = [c for c in ("case_id", "submitted_at", "analytics_text", "service", "category") if c in frame]
    packed = frame[columns].fillna("").astype(str).sort_values("case_id").to_csv(index=False).encode("utf-8")
    return hashlib.sha256(packed).hexdigest()


def _latest_analysis(frame: pd.DataFrame):
    case_hash = _data_hash(frame)
    run, rows = load_latest_analysis(case_hash, ENGINE)
    if not run:
        return None, []
    for row in rows:
        members = [m["case_id"] for m in row["members"]]
        row["member_ids"] = members
        row["members_df"] = frame[frame["case_id"].astype(str).isin(members)].copy()
        row["count"] = len(members)
        row["start_date"] = pd.to_datetime(row.get("start_date"), errors="coerce")
        row["end_date"] = pd.to_datetime(row.get("end_date"), errors="coerce")
    return run, rows


def _run_analysis(frame: pd.DataFrame, threshold: float, recurrence_min_cases: int = 3,
                  recurrence_min_dates: int = 2):
    texts = tuple(frame["analytics_text"].fillna("").astype(str).tolist())
    cache_key = _data_hash(frame)
    matrix, model_label, warning = compute_similarity(texts, cache_key)
    similarity, groups = form_clusters(frame.reset_index(drop=True), matrix, threshold)
    settings = {"similarity_threshold": threshold, "method": "complete-cohesion",
                "recurrence_min_cases": recurrence_min_cases, "recurrence_min_dates": recurrence_min_dates}
    save_analysis(frame.reset_index(drop=True), groups, model_label, threshold, settings, cache_key, ENGINE)
    return model_label, warning, similarity, groups


def _source_label(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No case data"
    sources = set(frame["source"].dropna().astype(str))
    if sources == {"synthetic"}:
        return "Synthetic demo data"
    if "imported" in sources and "synthetic" in sources:
        return "Synthetic demo data + imported pilot data"
    if "imported" in sources:
        return "Imported pilot data"
    return "Synthetic demo data"


def _latest_review_map() -> dict[str, dict]:
    reviews = list_reviews(ENGINE)
    if reviews.empty:
        return {}
    reviews["reviewed_at"] = pd.to_datetime(reviews["reviewed_at"], errors="coerce")
    reviews = reviews.sort_values("reviewed_at").drop_duplicates("cluster_id", keep="last")
    return {str(row.cluster_id): row._asdict() for row in reviews.itertuples(index=False)}


def _cluster_membership(clusters: list[dict]):
    membership, labels = {}, {}
    for cluster in clusters:
        labels[cluster["cluster_id"]] = cluster["label"]
        for case_id in cluster["member_ids"]:
            membership[str(case_id)] = cluster["cluster_id"]
    return membership, labels


def _safe_frame(frame: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    visible = frame.head(limit).copy()
    if "complaint_text" in visible:
        visible["complaint_text"] = visible["complaint_text"].map(redact_for_display)
    return visible


def _filter_view(frame: pd.DataFrame):
    if frame.empty:
        return frame
    left, right = st.columns(2)
    dates = pd.to_datetime(frame["submitted_at"], errors="coerce").dropna()
    if not dates.empty:
        date_range = left.date_input("Submitted between", value=(dates.min().date(), dates.max().date()), key="overview_dates")
        if isinstance(date_range, tuple) and len(date_range) == 2:
            frame = frame[(pd.to_datetime(frame["submitted_at"]).dt.date >= date_range[0]) &
                          (pd.to_datetime(frame["submitted_at"]).dt.date <= date_range[1])]
    services = sorted(frame["service"].dropna().astype(str).unique()) if "service" in frame else []
    districts = sorted(frame["district"].dropna().astype(str).unique()) if "district" in frame else []
    categories = sorted(frame["category"].dropna().astype(str).unique()) if "category" in frame else []
    service = left.multiselect("Service", services, key="overview_services")
    district = right.multiselect("District", districts, key="overview_districts")
    category = st.multiselect("Category", categories, key="overview_categories")
    if service:
        frame = frame[frame["service"].astype(str).isin(service)]
    if district:
        frame = frame[frame["district"].astype(str).isin(district)]
    if category:
        frame = frame[frame["category"].astype(str).isin(category)]
    return frame


def _recurring_cluster_ids(frame: pd.DataFrame, membership: dict[str, str],
                           minimum_cases: int = 3, minimum_dates: int = 2) -> set[str]:
    if frame.empty:
        return set()
    work = frame.copy()
    work["cluster_id"] = work["case_id"].astype(str).map(membership)
    recurring = set()
    for cluster_id, group in work.dropna(subset=["cluster_id"]).groupby("cluster_id"):
        if (group["case_id"].nunique() >= minimum_cases and
                pd.to_datetime(group["submitted_at"], errors="coerce").dt.date.nunique() >= minimum_dates):
            recurring.add(cluster_id)
    return recurring


def _overview(frame, clusters, membership, labels, alert_min, spike, location_min,
              recurrence_min_cases, recurrence_min_dates):
    st.subheader("Overview")
    selected = _filter_view(frame.copy())
    st.caption(f"Data source: **{_source_label(selected)}** · Dashboard is a decision-support view, not an official service statistic.")
    if selected.empty:
        st.info("No cases match these filters.")
        return
    recurring = _recurring_cluster_ids(selected, membership, recurrence_min_cases, recurrence_min_dates)
    selected_clusters = selected["case_id"].astype(str).map(membership)
    recurring_cases = int(selected_clusters.isin(recurring).sum())
    share = recurring_cases / len(selected)
    reviews = _latest_review_map()
    active_count = sum(1 for row in clusters if row["cluster_id"] in recurring)
    alerts = emerging_alerts(selected, membership, alert_min, spike, location_min)
    interventions = list_interventions(ENGINE)
    open_count, overdue_count = 0, 0
    today = date.today()
    if not interventions.empty:
        open_rows = interventions[interventions["status"].isin(["proposed", "in progress", "paused"])]
        open_count = len(open_rows)
        overdue_count = sum(pd.notna(row.due_date) and row.due_date < today for row in open_rows.itertuples())
    def count_true(column):
        return int(selected[column].fillna(False).astype(bool).sum()) if column in selected else None
    reopened = count_true("reopened")
    appealed = count_true("appealed")
    dissatisfied = int((pd.to_numeric(selected["feedback_rating"], errors="coerce") < 3).sum()) if "feedback_rating" in selected else None
    metrics = st.columns(6)
    metrics[0].metric("Cases", f"{len(selected):,}")
    metrics[1].metric("Cases in recurring clusters", f"{share:.1%}")
    metrics[2].metric("Active recurring clusters", active_count)
    metrics[3].metric("Emerging alerts", len(alerts))
    metrics[4].metric("Open interventions", open_count)
    metrics[5].metric("Overdue interventions", overdue_count)
    extra = [f"Reopened: {reopened}" if reopened is not None else None,
             f"Appealed: {appealed}" if appealed is not None else None,
             f"Feedback below 3: {dissatisfied}" if dissatisfied is not None else None]
    st.caption(" · ".join(x for x in extra if x) or "Reopened, appealed and feedback fields were not supplied.")
    st.caption(f"Recurring share = selected cases in a cluster with at least {recurrence_min_cases} distinct case IDs across at least {recurrence_min_dates} dates ÷ selected cases. Repeated issue does not mean repeated complainant.")
    if not clusters:
        st.info("Run analysis in Data & settings to populate recurring clusters and emerging alerts.")
    left, right = st.columns([1.4, 1])
    with left:
        trend = selected.copy()
        trend["week"] = pd.to_datetime(trend["submitted_at"]).dt.to_period("W-SUN").dt.start_time
        counts = trend.groupby("week").size().reset_index(name="complaints")
        fig = px.line(counts, x="week", y="complaints", markers=True, title="Weekly complaint count")
        fig.update_layout(xaxis_title="Week starting", yaxis_title="Cases", margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Cases by district**")
        district_counts = selected.groupby("district", dropna=False)["case_id"].nunique().reset_index(name="cases")
        district_counts["district"] = district_counts["district"].fillna("Unknown")
        # Suppress both the count and the district label for small location groups.
        visible_districts = district_counts[district_counts["cases"] >= location_min][["district", "cases"]].rename(columns={"cases": "case count"})
        hidden_count = int((district_counts["cases"] < location_min).sum())
        if hidden_count:
            visible_districts = pd.concat([visible_districts, pd.DataFrame([{
                "district": "Small-count districts suppressed", "case count": f"{hidden_count} district group(s)"
            }])], ignore_index=True)
        st.dataframe(visible_districts, hide_index=True, width="stretch")
        st.caption(f"District labels and counts below {location_min} cases are suppressed.")
    if clusters:
        cluster_rows = []
        for cluster in clusters:
            group = selected[selected["case_id"].astype(str).isin(cluster["member_ids"])]
            if group.empty:
                continue
            confidence, _ = cluster_confidence(float(cluster.get("cohesion") or 0), len(cluster["member_ids"]))
            cluster_rows.append({"Issue cluster": cluster["label"], "Cases in filters": group["case_id"].nunique(),
                                 "Date range": f"{pd.to_datetime(group.submitted_at).min():%Y-%m-%d} – {pd.to_datetime(group.submitted_at).max():%Y-%m-%d}",
                                 "Confidence": confidence, "Review": reviews.get(cluster["cluster_id"], {}).get("decision", "needs review")})
        st.markdown("**Top recurring issue clusters**")
        if cluster_rows:
            st.dataframe(pd.DataFrame(cluster_rows).sort_values("Cases in filters", ascending=False).head(8), hide_index=True, width="stretch")


def _investigate(frame, clusters, membership, labels):
    st.subheader("Investigate clusters")
    st.caption("Similarity scores are uncalibrated evidence scores, not probabilities. No cases are merged or changed in a source grievance system.")
    if not clusters:
        st.info("No saved analysis yet. Run analysis from Data & settings.")
        return
    reviews = _latest_review_map()
    search = st.text_input("Search issue labels", key="cluster_search").strip().lower()
    table_rows = []
    for cluster in clusters:
        group = frame[frame["case_id"].astype(str).isin(cluster["member_ids"])]
        if search and search not in cluster["label"].lower() and not any(search in text.lower() for text in group["analytics_text"].head(4)):
            continue
        confidence, why = cluster_confidence(float(cluster.get("cohesion") or 0), len(cluster["member_ids"]))
        start = pd.to_datetime(group["submitted_at"]).min()
        end = pd.to_datetime(group["submitted_at"]).max()
        languages = ", ".join(sorted(group["language"].dropna().astype(str).unique()))
        districts = ", ".join(sorted(group["district"].dropna().astype(str).unique()))
        table_rows.append({"Cluster": cluster["cluster_id"], "Issue label": cluster["label"], "Cases": len(group),
                           "Date range": f"{start:%Y-%m-%d} to {end:%Y-%m-%d}", "Languages": languages,
                           "Districts": districts, "Weekly trend": _trend_text(group),
                           "Confidence": confidence, "Review status": reviews.get(cluster["cluster_id"], {}).get("decision", "needs review")})
    if not table_rows:
        st.info("No issue clusters match this search.")
        return
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
    selected_id = st.selectbox("Open a cluster", [row["Cluster"] for row in table_rows], format_func=lambda cid: next((r["Issue label"] for r in table_rows if r["Cluster"] == cid), cid))
    cluster = next(item for item in clusters if item["cluster_id"] == selected_id)
    group = frame[frame["case_id"].astype(str).isin(cluster["member_ids"])].copy().sort_values("submitted_at")
    st.markdown(f"### {cluster['label']}")
    st.write(cluster["summary"])
    confidence, why = cluster_confidence(float(cluster.get("cohesion") or 0), len(group))
    a, b, c = st.columns(3)
    a.metric("Cluster confidence", confidence)
    b.metric("Mean complete-link cohesion", f"{float(cluster.get('cohesion') or 0):.2f}")
    c.metric("Distinct cases", group["case_id"].nunique())
    st.caption(why + " Similarity score is uncalibrated until checked against officer-labelled Hindi and English pairs.")
    case_view = group[[col for col in ["case_id", "submitted_at", "district", "service_stage", "category", "status", "complaint_text"] if col in group]].copy()
    if "complaint_text" in case_view:
        case_view["complaint_text"] = case_view["complaint_text"].map(redact_for_display)
    member_scores = {m["case_id"]: m["similarity_to_representative"] for m in cluster["members"]}
    case_view["Similarity to representative (score)"] = case_view["case_id"].astype(str).map(member_scores).round(3)
    st.markdown("**Redacted example text and local case references**")
    st.dataframe(case_view, hide_index=True, width="stretch")
    dates = group.copy()
    dates["week"] = pd.to_datetime(dates["submitted_at"]).dt.to_period("W-SUN").dt.start_time
    weekly = dates.groupby("week").size().reset_index(name="cases")
    if not weekly.empty:
        fig = px.bar(weekly, x="week", y="cases", title="Cluster complaint counts by week")
        st.plotly_chart(fig, width="stretch")
        if len(weekly) >= 5:
            base = weekly.tail(5).iloc[:-1]["cases"].mean()
            latest = weekly.iloc[-1]["cases"]
            st.caption(f"Latest week: {latest} cases; previous four observed weeks average: {base:.1f}. Counts only, with no service-volume denominator.")
    factors = compare_factors(frame, set(group["case_id"].astype(str)))
    st.markdown("**Possible root-cause factors to review**")
    if factors.empty:
        st.info("Insufficient structured evidence for a factor comparison.")
    else:
        st.dataframe(factors.head(12).assign(
            cluster_share=lambda x: x.cluster_share.map(lambda v: f"{v:.0%}"),
            baseline_share=lambda x: x.baseline_share.map(lambda v: f"{v:.0%}"),
            difference=lambda x: x.difference.map(lambda v: f"{v:+.0%}"),
        ), hide_index=True, width="stretch")
        st.caption(factor_explanation(factors.iloc[0]) + " No independent operational data is available; this is a low evidence hypothesis.")
    current_review = reviews.get(selected_id, {})
    st.markdown("**Officer review**")
    with st.form(f"review-{selected_id}"):
        decision = st.selectbox("Decision", ["confirmed", "edited", "rejected", "deferred"],
                                index=["confirmed", "edited", "rejected", "deferred"].index(current_review.get("decision", "deferred"))
                                if current_review.get("decision") in {"confirmed", "edited", "rejected", "deferred"} else 3)
        hypothesis = st.text_area("Hypothesis label or correction", value=current_review.get("hypothesis", cluster["label"]))
        reason = st.text_area("Reason and evidence reviewed (required)", value="")
        submitted = st.form_submit_button("Save officer review")
        if submitted:
            if not reason.strip():
                st.error("Enter a reason so the review history explains the decision.")
            else:
                add_review(selected_id, decision, hypothesis, reason, ENGINE)
                st.success("Officer review saved to the database.")
                st.rerun()
    with st.expander("Suggested preventive action (editable playbook)"):
        st.dataframe(pd.DataFrame(suggestions(cluster["label"])), hide_index=True, width="stretch")
        st.caption("Suggestions are not automatic actions. An officer must review and choose each intervention.")


def _trend_text(group: pd.DataFrame) -> str:
    series = group.assign(week=pd.to_datetime(group["submitted_at"]).dt.to_period("W-SUN")).groupby("week").size()
    if len(series) < 2:
        return "Insufficient weeks"
    latest, avg = int(series.iloc[-1]), float(series.iloc[:-1].tail(4).mean())
    if latest >= 1.5 * max(avg, 1):
        return f"Spike: {latest} vs {avg:.1f} prior-week average"
    return f"Latest {latest}; prior average {avg:.1f}"


def _alerts(frame, membership, labels, minimum, multiplier, location_min):
    st.subheader("Emerging issue alerts")
    st.caption(f"Rule: latest week ≥ {minimum} cases and ≥ {multiplier:.2f}× the previous four-week average. Location counts below {location_min} are suppressed. Alerts do not predict service failure.")
    if not membership:
        st.info("Run analysis to prepare cluster alerts.")
        return
    alerts = emerging_alerts(frame, membership, minimum, multiplier, location_min)
    if alerts.empty:
        st.info("No clusters meet the current alert threshold.")
        return
    alerts["issue"] = alerts["cluster_id"].map(labels)
    alerts["comparison"] = alerts.apply(lambda r: f"{int(r.latest_count)} vs prior 4-week avg {r.prior_four_week_average:.1f} ({r.multiplier:.2f}×)", axis=1)
    alerts["rate"] = alerts.apply(lambda r: f"{r.rate_per_1000:.2f} per 1,000 (denominator {r.rate_denominator:,.0f})"
                                   if pd.notna(r.rate_per_1000) else "Unavailable: denominator missing or inconsistent", axis=1)
    st.dataframe(alerts[["issue", "latest_week", "comparison", "rate", "districts"]].rename(columns={
        "issue": "Issue cluster", "latest_week": "Latest week", "comparison": "Observed count vs baseline",
        "rate": "Count rate (when denominator is valid)",
        "districts": "Districts (counts ≥ suppression minimum)"}), hide_index=True, width="stretch")
    st.info("An alert indicates an increase in the observed complaint count. It does not establish why the count changed.")
    st.caption("Rates use service_volume only when one consistent, positive period denominator is available for each represented service, district, and week.")


def _interventions(frame, clusters, reviews):
    st.subheader("Intervention tracker")
    st.caption("Officer actions and history are stored in the configured database. Before/after counts are descriptive; a decrease after an action does not prove the action caused it. Sample follow-up is synthetic.")
    cluster_options = {cluster["cluster_id"]: cluster["label"] for cluster in clusters}
    if not cluster_options:
        st.info("Run analysis before creating a cluster-linked intervention.")
        return
    with st.expander("Create an intervention", expanded=False):
        with st.form("create-intervention"):
            cluster_id = st.selectbox("Linked issue cluster", list(cluster_options), format_func=lambda c: cluster_options[c])
            linked = reviews.get(cluster_id, {}).get("hypothesis", "")
            if reviews.get(cluster_id, {}).get("decision") not in {"confirmed", "edited"}:
                st.warning("This issue hypothesis has not been confirmed or edited by an officer yet.")
            action = st.text_area("Action description")
            owner = st.text_input("Owner or team")
            c1, c2, c3 = st.columns(3)
            started = c1.date_input("Action start date", value=date.today())
            due = c2.date_input("Due date", value=date.today() + timedelta(days=30))
            review = c3.date_input("Review date", value=date.today() + timedelta(days=30))
            status = st.selectbox("Status", STATUSES)
            notes = st.text_area("Notes")
            submitted = st.form_submit_button("Save intervention")
            if submitted:
                if not action.strip():
                    st.error("Enter an action description.")
                else:
                    add_intervention({"cluster_id": cluster_id, "action_description": action.strip(),
                                      "linked_hypothesis": linked, "owner_team": owner.strip(),
                                      "started_on": started, "due_date": due, "review_date": review,
                                      "status": status, "notes": notes.strip(), "outcome_review": ""}, ENGINE)
                    st.success("Intervention saved.")
                    st.rerun()
    interventions = list_interventions(ENGINE)
    if interventions.empty:
        st.info("No interventions have been recorded yet.")
        return
    display = interventions.copy()
    display["cluster"] = display["cluster_id"].map(cluster_options).fillna("Prior analysis cluster")
    st.dataframe(display[["cluster", "action_description", "owner_team", "status", "started_on", "due_date", "review_date", "outcome_review"]], hide_index=True, width="stretch")
    selected = st.selectbox("Update an intervention", interventions["intervention_id"].tolist(),
                            format_func=lambda value: next((r.action_description[:70] for r in interventions.itertuples() if r.intervention_id == value), value))
    item = interventions[interventions["intervention_id"] == selected].iloc[0]
    with st.form(f"update-{selected}"):
        new_status = st.selectbox("New status", STATUSES, index=STATUSES.index(item["status"]) if item["status"] in STATUSES else 0)
        notes = st.text_area("Notes", value=item.get("notes") or "")
        outcome = st.text_area("Outcome review", value=item.get("outcome_review") or "")
        due_value = pd.to_datetime(item.get("due_date"), errors="coerce")
        due_date = st.date_input("Due date", value=due_value.date() if pd.notna(due_value) else date.today())
        review_value = pd.to_datetime(item.get("review_date"), errors="coerce")
        review_date = st.date_input("Review date", value=review_value.date() if pd.notna(review_value) else date.today())
        save = st.form_submit_button("Save update")
        if save:
            update_intervention(selected, {"status": new_status, "notes": notes, "outcome_review": outcome,
                                           "due_date": due_date, "review_date": review_date}, ENGINE)
            st.success("Intervention update and history saved.")
            st.rerun()
    start_value = pd.to_datetime(item.get("started_on"), errors="coerce")
    if pd.notna(start_value):
        start = start_value.normalize()
        member_to_cluster = {member_id: candidate["cluster_id"] for candidate in clusters for member_id in candidate["member_ids"]}
        cluster_cases = frame[frame["case_id"].astype(str).map(member_to_cluster) == item["cluster_id"]]
        before = frame[(pd.to_datetime(frame["submitted_at"]) >= start - pd.Timedelta(days=28)) &
                       (pd.to_datetime(frame["submitted_at"]) < start) &
                       (frame["case_id"].astype(str).map(member_to_cluster) == item["cluster_id"])]
        after = frame[(pd.to_datetime(frame["submitted_at"]) >= start) &
                      (pd.to_datetime(frame["submitted_at"]) < start + pd.Timedelta(days=28)) &
                      (frame["case_id"].astype(str).map(member_to_cluster) == item["cluster_id"])]
        left, right = st.columns(2)
        left.metric("Pre-action count · 28 days", len(before))
        right.metric("Post-action count · 28 days", len(after))
        before_rate = rate_for_period(frame, cluster_cases, start - pd.Timedelta(days=28), start)
        after_rate = rate_for_period(frame, cluster_cases, start, start + pd.Timedelta(days=28))
        if before_rate and after_rate:
            st.caption(f"Observed rates: before {before_rate['per_1000']:.2f}/1,000 (denominator {before_rate['denominator']:,.0f}); after {after_rate['per_1000']:.2f}/1,000 (denominator {after_rate['denominator']:,.0f}).")
        if len(after) == 0:
            st.caption("No post-action period is available in the loaded records yet. When available, this is a count comparison only.")
        st.caption(f"Comparison window: 28 days before and 28 days starting {start.date()}. Rates are shown only when service_volume is complete and consistent by service, district, and week.")
    with st.expander("Intervention history"):
        history = history_for(selected, ENGINE)
        if not history.empty:
            st.dataframe(history, hide_index=True, width="stretch")


def _data_settings(frame, threshold, minimum, multiplier, location_min):
    st.subheader("Data & settings")
    st.caption(f"Active analysis method: **{st.session_state.get('model_label', 'Not run yet')}**")
    if st.session_state.get("model_warning"):
        st.warning(st.session_state["model_warning"])
    st.markdown("#### Data quality snapshot")
    if frame.empty:
        st.info("No records are available to summarize.")
    else:
        quality_fields = ["district", "service", "category", "language", "status", "service_stage",
                          "resolution_code", "days_open", "feedback_rating", "service_volume"]
        quality_rows = []
        for field in quality_fields:
            if field not in frame:
                continue
            values = frame[field]
            missing = values.isna() | values.astype(str).str.strip().eq("")
            missing_count = int(missing.sum())
            quality_rows.append({"Field": field, "Missing": missing_count,
                                 "Missing share": f"{missing_count / len(frame):.1%}", "Rows": len(frame)})
        st.dataframe(pd.DataFrame(quality_rows), hide_index=True, width="stretch")
    with st.form("analysis-settings"):
        similarity_threshold = st.slider("Similarity threshold (uncalibrated)", 0.35, 0.90, float(threshold), 0.01,
                                         help="Higher values group fewer, more similar cases. The score is not a probability.")
        alert_minimum = st.number_input("Alert minimum latest-week cases", min_value=1, max_value=1000, value=int(minimum))
        alert_spike = st.number_input("Alert spike multiplier", min_value=1.0, max_value=10.0, value=float(multiplier), step=0.1)
        location_minimum = st.number_input("Minimum district count to show", min_value=1, max_value=100, value=int(location_min))
        recurrence_cases = st.number_input("Recurring cluster: minimum distinct cases", min_value=2, max_value=100, value=int(st.session_state.get("recurrence_min_cases", 3)))
        recurrence_dates = st.number_input("Recurring cluster: minimum distinct dates", min_value=2, max_value=100, value=int(st.session_state.get("recurrence_min_dates", 2)))
        analyze = st.form_submit_button("Save settings and run analysis", type="primary")
        if analyze:
            if frame.empty:
                st.error("There are no records to analyze.")
            else:
                with st.spinner("Loading the local multilingual model if available and analyzing cases…"):
                    try:
                        model, warning, _, _ = _run_analysis(frame.reset_index(drop=True), similarity_threshold,
                                                            int(recurrence_cases), int(recurrence_dates))
                        st.session_state["model_label"] = model
                        st.session_state["model_warning"] = warning
                        st.session_state["similarity_threshold"] = similarity_threshold
                        st.session_state["alert_minimum"] = int(alert_minimum)
                        st.session_state["alert_spike"] = float(alert_spike)
                        st.session_state["location_minimum"] = int(location_minimum)
                        st.session_state["recurrence_min_cases"] = int(recurrence_cases)
                        st.session_state["recurrence_min_dates"] = int(recurrence_dates)
                        st.success(f"Analysis saved with {model}.")
                    except Exception as exc:
                        st.error(f"Analysis could not be completed ({type(exc).__name__}). The source records were not changed.")
    st.markdown("#### CSV import")
    st.download_button("Download CSV template", data=template_csv(), file_name="grievance_pulse_template.csv", mime="text/csv")
    st.warning("Upload de-identified records only. Do not use names, phone numbers, email addresses, street addresses, or national ID numbers. Complaint text is kept for local review; obvious phone, email, and URL strings are redacted in the analytics copy.")
    if PUBLIC_DEMO:
        st.info("Public demo mode is active. CSV import is disabled so a public URL cannot expose uploaded citizen records. Import is available in local SQLite mode.")
    else:
        uploaded = st.file_uploader("Upload a de-identified CSV", type=["csv"], key="csv_upload")
        if uploaded is not None:
            try:
                raw_frame = parse_csv_bytes(uploaded.getvalue())
                existing = set(frame["case_id"].astype(str)) if not frame.empty else set()
                rows, errors = validate_dataframe(raw_frame, existing)
                has_personal_fields = any(is_personal_column(col) for col in raw_frame.columns)
                if has_personal_fields:
                    st.error("The uploaded file contains a personal identifier column. Remove that column and upload again; its row preview is hidden.")
                else:
                    preview_cols = [col for col in raw_frame.columns if str(col).strip().lower().replace(" ", "_") in
                                    {"case_id", "submitted_at", "department", "service", "category", "subcategory", "complaint_text", "language", "district", "status", "service_stage", "resolution_code"}]
                    preview = raw_frame[preview_cols].head(10).copy()
                    if "complaint_text" in preview:
                        preview["complaint_text"] = preview["complaint_text"].map(redact_for_display)
                    st.markdown("**Preview (first 10 rows; complaint text redacted for display)**")
                    st.dataframe(preview, hide_index=True, width="stretch")
                if not errors.empty:
                    st.error(f"Validation found {len(errors)} issue(s). Invalid rows are not imported.")
                    st.dataframe(errors, hide_index=True, width="stretch")
                st.caption(f"Accepted rows: {len(rows)} · Rejected rows: {len(errors)}. Invalid rows are reported, never silently skipped.")
                confirm = st.checkbox("I confirm this file contains only de-identified pilot data.", key="upload_confirm")
                if st.button("Import accepted rows", disabled=not confirm or not rows or has_personal_fields):
                    batch_id = add_ingestion_batch(len(rows), len(errors), uploaded.name, ENGINE)
                    count = insert_grievance_rows(rows, source="imported", batch_id=batch_id, engine=ENGINE)
                    st.success(f"Imported {count} rows; {len(errors)} rows were rejected and recorded in the batch summary.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not read this CSV ({type(exc).__name__}). No rows were imported.")
    st.markdown("#### Demo dataset")
    st.caption("Reset replaces only bundled synthetic rows. Imported rows, officer reviews, and intervention history remain stored.")
    if st.button("Reset synthetic demo dataset"):
        removed = reset_synthetic(ENGINE)
        if DEMO_CSV.exists():
            seeded = pd.read_csv(DEMO_CSV, keep_default_na=False)
            rows, errors = validate_dataframe(seeded)
            if errors.empty:
                insert_grievance_rows(rows, source="synthetic", engine=ENGINE)
                st.success(f"Replaced {removed} synthetic cases with {len(rows)} bundled synthetic cases. Imported rows and action history were retained.")
                st.rerun()
            else:
                st.error("The bundled demo file failed validation; synthetic rows were cleared but imported rows were retained.")
    st.markdown("#### Recent imports")
    batches_query = "SELECT created_at, file_name, accepted_rows, rejected_rows FROM ingestion_batches ORDER BY created_at DESC LIMIT 20"
    try:
        with ENGINE.connect() as connection:
            imports = pd.read_sql_query(batches_query, connection)
        if not imports.empty:
            st.dataframe(imports, hide_index=True, width="stretch")
        else:
            st.caption("No CSV import batches yet.")
    except Exception:
        st.caption("Import history is not available yet.")


ensure_demo_seed()
all_cases = load_grievances(ENGINE)
if not all_cases.empty:
    for idx, row in all_cases.iterrows():
        if not row.get("analytics_text"):
            analytics_text, language = prepare_text(str(row.get("complaint_text", "")))
            all_cases.at[idx, "analytics_text"] = analytics_text
            if not row.get("language"):
                all_cases.at[idx, "language"] = language
    latest_run, cluster_rows = _latest_analysis(all_cases)
else:
    latest_run, cluster_rows = None, []
if cluster_rows:
    saved_reviews = _latest_review_map()
    for cluster in cluster_rows:
        review = saved_reviews.get(cluster["cluster_id"], {})
        if review.get("decision") == "edited" and review.get("hypothesis"):
            cluster["label"] = review["hypothesis"]
membership, cluster_labels = _cluster_membership(cluster_rows)

if latest_run:
    st.session_state.setdefault("model_label", latest_run["model_label"])
    st.session_state.setdefault("similarity_threshold", float(latest_run["similarity_threshold"]))
    try:
        saved_settings = json.loads(latest_run.get("settings_json") or "{}")
    except (TypeError, ValueError):
        saved_settings = {}
    st.session_state.setdefault("recurrence_min_cases", int(saved_settings.get("recurrence_min_cases", 3)))
    st.session_state.setdefault("recurrence_min_dates", int(saved_settings.get("recurrence_min_dates", 2)))
    if "TF-IDF" in latest_run["model_label"]:
        st.session_state.setdefault("model_warning", "Saved analysis uses the TF-IDF fallback. Cross-language matching is limited.")
else:
    st.session_state.setdefault("model_label", "Not run yet")
    st.session_state.setdefault("recurrence_min_cases", 3)
    st.session_state.setdefault("recurrence_min_dates", 2)

st.title("Grievance Pulse")
st.caption("Hindi-English grievance analysis and repeat-issue prevention · synthetic-first decision-support demo")
st.warning("**SYNTHETIC DATA DEMONSTRATION.** Never upload real citizen information to this public app. Use de-identified records only in local pilot mode. This tool does not replace CM Helpline 181 or CPGRAMS and does not close, reject, forward, or penalize complaints.")
db_type = "PostgreSQL" if not DB_URL.startswith("sqlite") else "SQLite"
if db_type == "SQLite":
    st.caption(f"Database: {db_type} · {_source_label(all_cases)} · SQLite file is local and excluded from Git.")
else:
    st.caption(f"Database: {db_type} · {_source_label(all_cases)} · public demo mode: {'on' if PUBLIC_DEMO else 'off'}")

if all_cases.empty:
    st.warning("No records are loaded. Use Data & settings to reset the bundled synthetic dataset.")
tabs = st.tabs(["Overview", "Investigate clusters", "Alerts", "Intervention tracker", "Data & settings"])
with tabs[0]:
    _overview(all_cases, cluster_rows, membership, cluster_labels,
              int(st.session_state.get("alert_minimum", 5)), float(st.session_state.get("alert_spike", 1.5)),
              int(st.session_state.get("location_minimum", 5)),
              int(st.session_state.get("recurrence_min_cases", 3)), int(st.session_state.get("recurrence_min_dates", 2)))
with tabs[1]:
    _investigate(all_cases, cluster_rows, membership, cluster_labels)
with tabs[2]:
    _alerts(all_cases, membership, cluster_labels, int(st.session_state.get("alert_minimum", 5)),
            float(st.session_state.get("alert_spike", 1.5)), int(st.session_state.get("location_minimum", 5)))
with tabs[3]:
    _interventions(all_cases, cluster_rows, _latest_review_map())
with tabs[4]:
    _data_settings(all_cases, float(st.session_state.get("similarity_threshold", 0.62)),
                   int(st.session_state.get("alert_minimum", 5)), float(st.session_state.get("alert_spike", 1.5)),
                   int(st.session_state.get("location_minimum", 5)))
