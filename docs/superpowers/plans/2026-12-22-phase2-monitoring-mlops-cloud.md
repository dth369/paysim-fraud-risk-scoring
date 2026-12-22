# Phase 2 — Monitoring, MLOps & Cloud Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cover the job description's remaining gaps: "integrate with the transaction-monitoring system" (decision log plus a Streamlit dashboard), MLOps (CI, drift monitoring) and Cloud (Google Cloud Run), and fix the two minors deferred from phase 1.

**Architecture:**
- The API writes every decision, including its feature values, to SQLite through `DecisionLog`, and exposes `/decisions`, `/stats` and `/drift`.
- The Streamlit dashboard is a separate service that only talks to the API over HTTP, so it deploys as its own Cloud Run service.
- Drift is measured with PSI: live features are compared against a reference sample from the valid set, saved at training time.

**Tech Stack:** FastAPI, SQLite (stdlib `sqlite3`), Streamlit, httpx, GitHub Actions, Docker, Google Cloud Run + Artifact Registry.

**Spec:** No spec file. Requirements come from the conversation of 2026-12-22 (scope A→E, Cloud = Google Cloud Run) and the phase 1 plan `docs/superpowers/plans/2026-12-04-paysim-fraud-detection.md`.

## Global Constraints

- Work on branch `feat/fraud-pipeline`. **Do not merge into `main` and do not push**: the user will push later.
- Commits carry **no** `Co-Authored-By: Claude` line.
- Python 3.14. The API image pins library versions (`requirements-api.txt`) to match the pickled models.
- Out-of-scope types (CASH_IN, PAYMENT, DEBIT) are still logged as decisions but do **not** go into `DestHistory`.
- PSI thresholds: `< 0.1` = `ok`, `0.1–0.25` = `warn`, `> 0.25` = `drift`. 10 bins, cut at the reference set's quantiles.
- Cloud Run: region `asia-southeast1`, API `--memory 1Gi`, port 8000. The actual deploy requires the user to run `gcloud auth login`, and the deploy step needs the user's confirmation before it runs.

## Review Focus

1. Concurrent requests to the same `nameDest` must not raise "deque mutated during iteration" (test in Task 1).
2. `/decisions` and `/drift` with no data yet → return an empty list / `status: "insufficient_data"`, not 500 (Tasks 3, 5).
3. A feature in the live data with constant values or values outside the reference range → PSI stays finite, with no division by zero or log(0) (Task 5).
4. The dashboard cannot reach the API → show a clear error instead of a traceback (Task 4).
5. CI has no real data → the Docker build in CI uses a model trained on synthetic data and must not need `data/` (Task 2).

---

### Task 1 (A): Fix 2 deferred minors

**Files:** Modify `src/api/main.py`, `Dockerfile`, `tests/test_api.py`

**Interfaces:**
- Produces:
  - `create_default_app() -> FastAPI`, which reads `MODEL_DIR`; uvicorn runs it with `--factory`. The module-level `app` is removed, so importing `api.main` loads nothing.
  - `app.state.lock: threading.Lock` wraps the read features → score → update history sequence.

- [ ] Test `test_concurrent_requests_same_dest`: 8 threads send 400 requests in total, all with the same `nameDest="CZ"` and `step=5` → all return 200; `app.state.history.features("CZ", 6)["dest_txn_count_24h"] == 400`.
- [ ] Test `test_import_does_not_load_models`: `importlib.reload(api.main)` and assert `not hasattr(api.main, "app")`.
- [ ] Run → the import test fails (the concurrency test may pass by luck: that is a race, see the ruling).
- [ ] Implement the lock and the factory. Dockerfile CMD: `uvicorn api.main:create_default_app --factory --app-dir src --host 0.0.0.0 --port 8000`.
- [ ] Full suite PASS → commit `fix: thread-safe history and lazy app factory`.

### Task 2 (B): CI with GitHub Actions

**Files:**
- Create `src/fraud/synthetic.py`: move `make_paysim` here from `tests/conftest.py`; conftest imports it.
- Create `scripts/make_demo_model.py`: `python scripts/make_demo_model.py --out models` trains on 3,000 synthetic rows with 2 trials, for CI and the demo.
- Create `.github/workflows/ci.yml`.

**Interfaces:** `make_paysim(n=200, n_steps=10, fraud_rate=0.05, seed=42) -> pd.DataFrame` (unchanged signature).

`ci.yml`, two jobs, run on `push` and `pull_request`:
1. `test`: ubuntu-latest, `actions/setup-python` with python `3.14`, pip cache, `pip install -r requirements.txt`, `pytest -q`.
2. `docker`: needs `test`. Run `make_demo_model.py --out models`, `docker build -t fraud-api .`, `docker run -d -p 8000:8000`, poll `curl -fs localhost:8000/health` for at most 60s, then send one `/score` request and expect HTTP 200.

- [ ] Run `make_demo_model.py` locally into a temp directory → it has 4 artifacts.
- [ ] Validate the YAML (`python -c "import yaml; yaml.safe_load(...)"`). Since nothing is pushed, CI cannot run on GitHub yet; reproduce the docker job locally with the demo model.
- [ ] Commit `ci: tests and docker smoke test on GitHub Actions`.

### Task 3 (C1): Decision log + API endpoints

**Files:** Create `src/fraud/decision_log.py`, `tests/test_decision_log.py`; modify `src/api/main.py`, `tests/test_api.py`

**Interfaces:**
- `DecisionLog(path: Path)` (thread-safe via a lock, one connection per call):
  - `write(record: dict) -> None`. Columns: `ts` (ISO UTC), `step`, `type`, `amount`, `nameOrig`, `nameDest`, `risk_score`, `probability`, `decision`, `reasons` (JSON), `features` (JSON; `{}` for out-of-scope types), `latency_ms`.
  - `recent(limit: int = 100, decision: str | None = None) -> list[dict]`, newest first.
  - `stats() -> dict`: `{"total": int, "by_decision": {"APPROVE": n, "REVIEW": n, "BLOCK": n}, "flag_rate": float, "p95_latency_ms": float | None, "by_step": [{"step", "total", "flagged"}]}`.
  - `features_frame(limit: int = 5000) -> pd.DataFrame`: features of the most recent in-scope decisions.
- API: env `DECISION_DB` (default `ROOT/decisions.db`); `create_app(model_dir, decision_db: Path | None = None)`.
  - `GET /decisions?limit=100&decision=REVIEW` → `list[DecisionRecord]`
  - `GET /stats`
  - `.gitignore` adds `decisions.db`.

- [ ] Tests for `DecisionLog`: write 3 records → `recent(2)` returns 2, newest first; filtering by decision works; `stats()` with an empty DB → `total == 0`, `flag_rate == 0.0`, `p95_latency_ms is None`.
- [ ] API tests: after 2 calls to `/score`, `/decisions` returns 2 records with non-empty `reasons`; `/stats.total == 2`; `/decisions` on a new DB → `[]`.
- [ ] RED → implement → GREEN → commit `feat: decision log with /decisions and /stats`.

### Task 4 (C2): Streamlit dashboard

**Files:** Create `dashboard/app.py`, `dashboard/client.py`, `dashboard/requirements.txt`, `Dockerfile.dashboard`, `tests/test_dashboard_client.py`; modify `docker-compose.yml`, `requirements.txt` (+ `streamlit`)

**Interfaces:**
- `dashboard/client.py`: `ApiClient(base_url: str)` with `stats()`, `decisions(limit, decision)`, `drift()`, `score(tx: dict)`. Each one raises `ApiUnavailable(str)` when the connection fails or the API returns ≥ 500.
- `app.py` (env `API_URL`, default `http://localhost:8000`):
  - KPI row: total transactions scored, % flagged, BLOCK count, REVIEW count, p95 latency.
  - Flag-rate chart by step.
  - REVIEW/BLOCK queue table, newest first, with a "Lý do" column showing the top-3 SHAP reasons as text.
  - A "Chấm điểm thử" form for one transaction.
  - A "Drift" tab (filled in Task 5).
  - Auto-refresh every 5s via `st.fragment(run_every=5)`.
  - API unreachable → `st.error` with the URL, no traceback.
- Load the **dataviz** skill before writing chart code.
- `docker-compose.yml` gets a `dashboard` service (port 8501, `API_URL=http://api:8000`).

- [ ] Client tests using `httpx.MockTransport`: a 200 response returns JSON; `ConnectError` → `ApiUnavailable`; a 503 response → `ApiUnavailable`.
- [ ] RED → implement → GREEN.
- [ ] Run `streamlit run dashboard/app.py --server.headless true` → `curl localhost:8501/_stcore/health` returns `ok`. Run `simulate.py --n 2000` against the API and check that the data shows up through `/stats`.
- [ ] `docker compose up --build` → all three services are healthy.
- [ ] Commit `feat: Streamlit monitoring dashboard`.

### Task 5 (D): Drift monitoring (PSI)

**Files:** Create `src/fraud/drift.py`, `tests/test_drift.py`; modify `src/fraud/train.py` (save `models/reference.joblib`), `src/api/main.py` (`GET /drift`), `dashboard/app.py` (Drift tab), `tests/test_train.py`, `tests/test_api.py`

**Interfaces:**
- `psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float`. Bin edges come from the reference quantiles (unique values), with the outer edges set to ±inf. Proportions are clipped to at least `1e-4` before taking the log.
- `drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame` with columns `feature, psi, status`, sorted by `psi` descending.
- `train.py` saves `reference.joblib`: a DataFrame of 20,000 valid rows (sample, seed 42) containing `FEATURES` plus a `probability` column.
- `GET /drift?limit=5000`:
  - With fewer than 500 in-scope decisions → `{"status": "insufficient_data", "n": n}`.
  - Otherwise → `{"status": "ok"|"warn"|"drift" (worst feature), "n": n, "features": [...]}`.

- [ ] Tests:
  - `psi(x, x) < 0.01`
  - `psi(normal(0,1), normal(1,1)) > 0.25`
  - Constant current data → finite result
  - Current data entirely outside the reference range → finite and > 0.25
  - `drift_report` returns the right status per threshold
  - The training smoke test requires `reference.joblib`
  - The API `/drift` with no data → `insufficient_data`
- [ ] RED → implement → GREEN.
- [ ] Retrain on full data (to get `reference.joblib`), run `simulate.py --n 3000`, and record which features drift. The test period really did shift, so this is the demo.
- [ ] Commit `feat: PSI drift monitoring`.

### Task 6 (E): Deploy to Google Cloud Run

**Files:** Create `deploy/cloudrun.sh`, `.gcloudignore`; modify `README.md`

**Interfaces:** `bash deploy/cloudrun.sh <PROJECT_ID>`:
1. Enable `run.googleapis.com` and `artifactregistry.googleapis.com`.
2. Create the Artifact Registry repo `fraud` (docker, `asia-southeast1`) if it does not exist.
3. `gcloud auth configure-docker asia-southeast1-docker.pkg.dev`.
4. Build and push the images `fraud-api` and `fraud-dashboard`.
5. `gcloud run deploy fraud-api --memory 1Gi --port 8000 --allow-unauthenticated --max-instances 1`.
6. Read the API URL, then `gcloud run deploy fraud-dashboard --port 8501 --set-env-vars API_URL=<url> --allow-unauthenticated --max-instances 1`.
7. Print both URLs.

`--max-instances 1` keeps the history and the decision log in one instance and limits cost. Cloud Run's SQLite is ephemeral; this is noted in the README.

- [ ] Write the script and check it with `bash -n`.
- [ ] Prerequisites on the user's side: install the Google Cloud SDK, run `gcloud auth login`, create a project with billing → **ask the user for confirmation** before running the deploy.
- [ ] After deploying: `curl <api>/health` returns `model_loaded: true`; the dashboard URL opens. Put both links in the README.
- [ ] Commit `deploy: Google Cloud Run script and docs`.

### Task 7: Update README

- [ ] Add a "Monitoring" section (dashboard screenshot or GIF + explanation of PSI drift), a CI badge (shown once the repo is on GitHub), "Live demo" links, and an updated architecture diagram (dashboard, decision log, drift). Move the finished items out of "Next steps". Run the whole suite → commit `docs: phase 2 README`.
