# Grievance Pulse

Hindi-English grievance analysis and repeat-issue prevention MVP. This is a **synthetic-data demonstration** for a single-department pilot. It illustrates an officer-reviewed path from case evidence to a preventive action and later follow-up. It is an analytics layer, not a replacement for CM Helpline 181 or CPGRAMS.

> **Privacy:** Never place real citizen information on the public demo. The hosted configuration is intended for synthetic records only and disables CSV import. Local pilot imports are for de-identified data only. This project is not a production government system.

## What is included

- Streamlit dashboard for overview, issue clusters, emerging alerts, officer review, and intervention tracking.
- A 180-row synthetic dataset covering 12 weeks, three fictional districts, Hindi, English, and mixed Hindi-English examples.
- Local SQLite storage by default; SQLAlchemy supports PostgreSQL through `DATABASE_URL` or Streamlit secrets.
- Cached local multilingual sentence embeddings using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- A pinned CPU-only PyTorch runtime, suited to CPU inference on Community Cloud.
- A cached TF-IDF fallback when the multilingual model cannot load. Fallback results are explicitly labelled and have limited cross-language matching.
- CSV template, row-level validation, rejected-row report, demo reset that preserves imported data, and an import history.
- Persistent officer review, intervention, and intervention-history tables.

All displayed sample counts and follow-up records are synthetic. They are not official Madhya Pradesh statistics. A decrease in complaints after an action is a descriptive before/after observation and does not establish that the action caused the decrease.

## Run locally (Python 3.11)

From the project root, create and activate a virtual environment, then install the pinned dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PUBLIC_DEMO_MODE = "false"
python -m streamlit run app.py
```

On macOS/Linux, use:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PUBLIC_DEMO_MODE=false
python -m streamlit run app.py
```

The app creates `data/grievance_pulse.db` on first run and loads `data/synthetic_demo.csv`. The local database is ignored by Git. Local CSV import requires the explicit `PUBLIC_DEMO_MODE=false` opt-in and accepts de-identified pilot data only. Without that flag, the app stays synthetic-only. PostgreSQL is always synthetic-only in this unauthenticated app; it is intended for persistent public demo actions, not real citizen data.

### Model loading and fallback

The model is loaded lazily only when an analysis run is requested, cached in memory with Streamlit's resource cache, and reused for later runs. Embedding results are cached for the current data fingerprint. The first multilingual run needs network access to download the model files into the normal Hugging Face/Sentence Transformers cache. No complaint text is sent to an external inference API. PyTorch is pinned to its CPU wheel from the [official CPU wheel index](https://download.pytorch.org/whl/cpu/), avoiding CUDA downloads on the CPU-only host.

If the model download or load fails, the analysis continues with TF-IDF character and word features. The UI warns that cross-language matching is limited. To select this fallback intentionally (for example, when testing an offline environment), set `GRIEVANCE_MODEL_MODE=tfidf` before starting Streamlit.

### Local PostgreSQL (optional)

Set `DATABASE_URL` to a PostgreSQL connection string using the `postgresql://` scheme. The app uses the bundled `psycopg` driver. Keep credentials in an environment variable or an untracked `.streamlit/secrets.toml`; never commit passwords. SQLite remains the zero-configuration local default.

## Tests

```powershell
python -m pytest -q
```

The tests cover CSV validation and redaction, complete-cohesion clustering, alert thresholds, and persistence/reset behavior. Run them before pushing project changes.

## Streamlit Community Cloud deployment

Use a **persistent managed PostgreSQL database** for hosted officer reviews and interventions. Community Cloud's app filesystem should not be treated as durable storage. Configure a PostgreSQL database with SSL and keep its connection string private.

1. Create an empty GitHub repository (public or private). In the extracted project folder, initialize Git if needed, then stage and push the app:

   ```powershell
   git init -b main
   git add .
   git commit -m "Initial Grievance Pulse application"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY>.git
   git push -u origin main
   ```

   In this working directory, Git is already initialized on `main`. If `git init` reports that the repository already exists, continue. The root `app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, and `data/synthetic_demo.csv` are included. Do **not** upload `.streamlit/secrets.toml`, `.env`, or a local `.db` file.

   If Git asks for an author identity before committing, set a repository-local name and email first with `git config user.name "Your Name"` and `git config user.email "you@example.com"`.
2. Create a persistent PostgreSQL database with your chosen provider. Copy its PostgreSQL connection URL and make sure the provider permits connections from Streamlit Community Cloud. Use the provider's pooled connection URL if it recommends one for serverless apps.
3. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize access to the repository.
4. Choose **Create app** and select the GitHub repository and branch. Set the main file path to `app.py`.
5. Open **Advanced settings**. Select **Python 3.11** to match local development.
6. In **Secrets**, add the following TOML, replacing the example value with the private connection URL:

   ```toml
   DATABASE_URL = "paste-your-provider-postgresql-url-here"
   PUBLIC_DEMO_MODE = true
   ```

   Keep `PUBLIC_DEMO_MODE = true` on the public URL. This disables CSV import and limits the shared app to the bundled synthetic cases. Do not put a citizen dataset in the hosted database.

7. Click **Save** and deploy. Community Cloud installs the pinned dependencies from `requirements.txt`; the first analysis may take longer while the multilingual model is downloaded. If its download fails, the app remains usable and labels its TF-IDF fallback.
8. When the app is running, open **Data & settings** and run analysis. Confirm the visible synthetic-data banner, review the clusters, create a sample intervention, and make sure it appears in the tracker.
9. Restart the app from the Community Cloud workspace, reopen it, and confirm the intervention is still present. This checks that the configured PostgreSQL database is being used.
10. Copy the assigned `https://…streamlit.app` URL only after these checks succeed. The live URL is not created or verified as part of preparing this repository.

Streamlit Community Cloud's deployment flow asks for the repository, branch, entrypoint, Python version, and secrets in its app creation settings. See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) for the current interface.

## Public demo and privacy behavior

- The app shows a persistent synthetic-data warning and labels every dataset source.
- A configured PostgreSQL deployment defaults to public-demo mode. Set `PUBLIC_DEMO_MODE = true` explicitly in Cloud secrets; the upload control is disabled in that mode.
- Use only synthetic data on the public URL. Anyone with access to a public app can see its records and use its demo controls.
- In local pilot mode, upload only de-identified records. Name, phone, email, address, and national-ID columns are rejected. Obvious phone numbers, email addresses, and URLs are redacted from the text copy used for analysis and display.
- The data format intentionally has no person-matching feature. A recurring issue cluster represents distinct case references, never a repeated complainant.
- District counts below the configured suppression minimum are hidden. Alerts are counts unless a validated service-volume denominator is available.
- For rates, `service_volume` must be a consistent period-level denominator repeated on cases for the same service, district, and week. Rates are suppressed if the denominator is missing, zero, or inconsistent.
- The TF-IDF fallback may not find cross-language matches. Similarity scores are uncalibrated scores, not probabilities. Cluster and root-cause findings are review prompts, not proof of cause.
- Before using real grievance data, a deployment needs approved hosting and data residency, authentication and access controls, security review, data-retention rules, privacy approval, validated local models and thresholds, and an operating process for corrections and oversight.

## Project layout

```text
app.py                         Streamlit entry point
src/db.py                      SQLite/PostgreSQL persistence and history
src/ingest.py                  CSV validation and safe preparation
src/nlp/preprocess.py          Language hints, normalization and redaction
src/nlp/embeddings.py          Lazy cached multilingual model and TF-IDF fallback
src/analytics/clustering.py    Similarity grouping with cohesion checks
src/analytics/alerts.py        Weekly count-based emerging alerts
src/analytics/root_causes.py   Descriptive baseline comparisons
src/analytics/recommendations.py  Editable action playbook
data/synthetic_demo.csv        Bundled synthetic demonstration records
.streamlit/config.toml         App theme and upload configuration
.streamlit/secrets.toml.example  Safe example only; no credentials
tests/                         Automated tests
```

## Scope and limitations

The app does not integrate with CM Helpline, CPGRAMS, WhatsApp, SMS, or external inference APIs. It does not perform speech recognition, identity matching, household-level mapping, automated forwarding/closure/rejection, or causal inference. Synthetic service standards and official statistics are not claimed. Any real pilot requires approvals and a security/privacy review before use.
