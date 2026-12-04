# PaySim Fraud Detection & Risk Scoring — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Project portfolio 3 ngày cho vị trí AI Engineer (Fraud/Anomaly/Risk Scoring): từ dữ liệu PaySim → feature → model → risk score 0–1000 → FastAPI + Docker, có MLflow.

**Architecture:** Thư viện `src/fraud/` (data, features, history, evaluate, explain, train) dùng chung cho cả train offline và API online. Feature lịch sử theo tài khoản đích có 2 cách tính (batch cho train, online cho API) và được test để cho ra cùng kết quả. API nạp `models/` (model + metadata ngưỡng) và trả điểm, quyết định, top lý do SHAP.

**Tech Stack:** Python (venv), pandas, numpy, scikit-learn, LightGBM, imbalanced-learn, Optuna, MLflow, SHAP, DuckDB, FastAPI, Pydantic v2, pytest, Docker Compose.

**Spec:** Không có file spec — yêu cầu lấy từ hội thoại ngày 2026-12-04 (JD AI Engineer + phạm vi 3 ngày), tóm tắt ở Goal và Global Constraints.

## Global Constraints

- Dữ liệu: `data/PS_20174392719_1491204439457_log.csv` (6.362.620 dòng, 11 cột, không thiếu, không trùng). Không commit thư mục `data/`.
- Chỉ train/score trên `type ∈ {TRANSFER, CASH_OUT}` (100% ca gian lận nằm ở đây). Các type khác qua API → `APPROVE`, score 0.
- Chia dữ liệu **theo thời gian** (cột `step`), không chia ngẫu nhiên: train 70% / valid 15% / test 15% theo thứ tự `step`. Không có `step` nào nằm ở 2 tập.
- Không dùng cột `isFlaggedFraud` làm feature; chỉ dùng làm mốc so sánh (luật cũ bắt 16/8.213 ca).
- Metric chính: PR-AUC, Recall@Precision≥0.90. Không báo Accuracy.
- Chi phí: bỏ sót gian lận = `amount` của giao dịch; cảnh báo nhầm = `REVIEW_COST = 50`.
- Risk score = `round(p * 1000)`, số nguyên 0–1000. Quyết định: `BLOCK` nếu p ≥ `block_threshold`, `REVIEW` nếu p ≥ `review_threshold`, còn lại `APPROVE`.
- Seed cố định `RANDOM_STATE = 42`.
- Thư mục bị gitignore: `data/`, `models/`, `mlruns/`, `.venv/`.
- Giới hạn thời gian 3 ngày: Day 1 = Task 1–4, Day 2 = Task 5–7, Day 3 = Task 8–10.

## Review Focus

1. Request API với `type` ngoài phạm vi (CASH_IN, PAYMENT, DEBIT) → trả `APPROVE`, score 0, không lỗi 500 (test ở Task 8).
2. `nameDest` chưa từng xuất hiện → feature lịch sử = 0, `dest_seen_before = 0`, không KeyError (test ở Task 4).
3. `oldbalanceOrg = 0` → `amount_to_balance` không chia cho 0, không ra inf/NaN (test ở Task 3).
4. `amount ≤ 0` hoặc số dư âm hoặc `type` lạ → API trả 422 (test ở Task 8).
5. Thư mục model thiếu → `/health` báo `model_loaded: false` và `/score` trả 503, không crash lúc khởi động (test ở Task 8).

---

## File Structure

```
fraud-detection/
├── requirements.txt
├── .gitignore
├── sql/eda.sql                    # truy vấn EDA (DuckDB)
├── reports/                       # eda.md, results.md, hình (sinh ra)
├── src/fraud/
│   ├── config.py                  # hằng số, đường dẫn
│   ├── data.py                    # load + lọc type + chia theo thời gian
│   ├── features.py                # feature không trạng thái
│   ├── history.py                 # feature lịch sử nameDest (batch + online)
│   ├── evaluate.py                # metric, ngưỡng theo chi phí, score, quyết định
│   ├── explain.py                 # SHAP top lý do
│   ├── eda.py                     # chạy sql/eda.sql → reports/eda.md
│   └── train.py                   # pipeline train + MLflow + lưu artifact
├── src/api/main.py                # FastAPI
├── scripts/simulate.py            # bắn giao dịch vào API, đo p95
├── tests/                         # pytest, một file cho mỗi module
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

### Task 1: Môi trường + load & chia dữ liệu

**Files:**
- Create: `requirements.txt`, `.gitignore`, `src/fraud/__init__.py`, `src/fraud/config.py`, `src/fraud/data.py`, `tests/test_data.py`, `pyproject.toml` (chỉ để pytest tìm `src`: `[tool.pytest.ini_options] pythonpath = ["src"]`)

**Interfaces:**
- Produces:
  - `config.py`: `ROOT`, `DATA_PATH`, `MODEL_DIR`, `REPORT_DIR`, `FRAUD_TYPES = ("TRANSFER", "CASH_OUT")`, `RANDOM_STATE = 42`, `REVIEW_COST = 50.0`, `TARGET = "isFraud"`
  - `load_raw(path: Path, nrows: int | None = None) -> pd.DataFrame` (dtype: `type` category, số float64, `step` int32)
  - `filter_fraud_types(df) -> pd.DataFrame`
  - `time_split(df, valid_frac=0.15, test_frac=0.15) -> tuple[DataFrame, DataFrame, DataFrame]` — sắp theo `step`, cắt tại ranh giới `step` (cả nhóm `step` vào cùng một tập)

- [ ] **Step 1:** `git init`; tạo `.venv` bằng Python 3.14; `pip install -r requirements.txt` (pandas, numpy, scikit-learn, lightgbm, imbalanced-learn, optuna, mlflow, shap, duckdb, fastapi, uvicorn, httpx, pydantic, joblib, pytest, matplotlib). Nếu lightgbm/shap không có wheel cho 3.14 → cài Python 3.12 bằng `uv python install 3.12` và tạo venv từ đó.
- [ ] **Step 2: Viết test fail** trong `tests/test_data.py` trên DataFrame giả 10 step:
  - `test_filter_keeps_only_fraud_types`: sau lọc `set(df.type) <= {"TRANSFER","CASH_OUT"}`
  - `test_time_split_no_step_overlap`: `train.step.max() < valid.step.min()` và `valid.step.max() < test.step.min()`
  - `test_time_split_preserves_rows`: `len(train)+len(valid)+len(test) == len(df)`
- [ ] **Step 3:** `pytest tests/test_data.py -v` → FAIL (ImportError)
- [ ] **Step 4:** Implement `config.py`, `data.py`
- [ ] **Step 5:** `pytest tests/test_data.py -v` → PASS
- [ ] **Step 6:** Commit `feat: project setup, data loading and time split`

### Task 2: EDA bằng SQL (DuckDB)

**Files:**
- Create: `sql/eda.sql`, `src/fraud/eda.py`, `tests/test_eda.py`

**Interfaces:**
- Produces: `run_eda(csv_path: Path, sql_path: Path) -> list[tuple[str, pd.DataFrame]]`; `python -m fraud.eda` ghi `reports/eda.md`
- `sql/eda.sql`: các truy vấn tách bằng dòng `-- name: <tên>`; bảng nguồn tên `tx` (view `read_csv_auto`). Ít nhất 6 truy vấn: `fraud_by_type`, `fraud_by_hour` (`step % 24`), `amount_quantiles_fraud_vs_normal`, `rule_baseline` (isFlaggedFraud so với isFraud), `orig_balance_emptied` (tỷ lệ gian lận khi `newbalanceOrig = 0`), `dest_reuse` (số lần nameDest xuất hiện, gian lận vs bình thường)

- [ ] **Step 1: Test fail** `test_run_eda_returns_named_frames`: chạy trên CSV giả 20 dòng ghi vào `tmp_path`; kết quả có đủ 6 tên trên, mỗi phần tử là DataFrame không rỗng
- [ ] **Step 2:** Chạy → FAIL
- [ ] **Step 3:** Implement (tách file SQL theo `-- name:`, `duckdb.sql(...).df()`; ghi markdown bằng `DataFrame.to_markdown`, cần `tabulate` trong requirements)
- [ ] **Step 4:** Test PASS; chạy thật `python -m fraud.eda` → `reports/eda.md` có `rule_baseline` cho thấy 16 ca
- [ ] **Step 5:** Commit `feat: SQL EDA with DuckDB`

### Task 3: Feature không trạng thái

**Files:**
- Create: `src/fraud/features.py`, `tests/test_features.py`

**Interfaces:**
- Produces: `add_stateless_features(df) -> pd.DataFrame` (trả bản sao, thêm cột); `STATELESS_FEATURES: list[str]` gồm đúng:
  `amount`, `log_amount = log1p(amount)`, `is_transfer` (0/1), `hour = step % 24`,
  `orig_balance_error = oldbalanceOrg - amount - newbalanceOrig`,
  `dest_balance_error = oldbalanceDest + amount - newbalanceDest`,
  `orig_emptied = (newbalanceOrig == 0)` (0/1),
  `dest_zero_before_after = (oldbalanceDest == 0 & newbalanceDest == 0)` (0/1),
  `amount_to_balance = amount / (oldbalanceOrg + 1)`

- [ ] **Step 1: Test fail:**
  - `test_balance_errors`: một dòng `oldbalanceOrg=1000, amount=300, newbalanceOrig=700, oldbalanceDest=0, newbalanceDest=300` → cả hai error == 0
  - `test_amount_to_balance_zero_balance_is_finite`: `oldbalanceOrg=0, amount=500` → `amount_to_balance == 500` và `np.isfinite`
  - `test_does_not_mutate_input`: cột của input không đổi
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: stateless transaction features`

### Task 4: Feature lịch sử tài khoản đích (batch + online)

PaySim: `nameOrig` gần như chỉ xuất hiện 1 lần, nên velocity tính theo **`nameDest`**. Cửa sổ = 24 step **trước đó** (không tính giao dịch hiện tại và giao dịch cùng step, để không leak).

**Files:**
- Create: `src/fraud/history.py`, `tests/test_history.py`

**Interfaces:**
- Produces:
  - `HISTORY_FEATURES = ["dest_txn_count_24h", "dest_amount_sum_24h", "dest_seen_before"]`
  - `add_history_features_batch(df, window: int = 24) -> pd.DataFrame` — với mỗi dòng: đếm/tổng `amount` của các dòng cùng `nameDest` có `step ∈ [step - window, step - 1]`; `dest_seen_before` = 1 nếu có bất kỳ dòng cùng `nameDest` với `step` nhỏ hơn (toàn bộ quá khứ)
  - `class DestHistory`: `__init__(window: int = 24)`, `features(name_dest: str, step: int) -> dict[str, float]` (đọc, không ghi), `update(name_dest: str, step: int, amount: float) -> None`. Lưu `dict[str, deque[(step, amount)]]` + `set` các dest đã thấy; bỏ phần tử cũ hơn `step - window`

- [ ] **Step 1: Test fail:**
  - `test_batch_window_excludes_current_and_same_step`: dest `D1` có giao dịch ở step 1 (100), 1 (50), 10 (20), 30 (5) → dòng step 10: count=2, sum=150; dòng step 30: count=1 (chỉ step 10), sum=20; dòng step 1: count=0, seen=0
  - `test_unseen_dest_online_is_zero`: `DestHistory().features("NEW", 5)` == `{"dest_txn_count_24h": 0, "dest_amount_sum_24h": 0.0, "dest_seen_before": 0}`
  - `test_online_matches_batch`: DataFrame ngẫu nhiên 500 dòng, 20 dest, step 1..100 (seed 42). Duyệt theo step: với mỗi step, lấy `features` cho tất cả dòng của step đó trước, rồi mới `update` → khớp batch (`np.allclose`)
- [ ] **Step 2:** FAIL → **Step 3:** Implement batch bằng sort theo (`nameDest`, `step`) và tổng tích lũy theo step + `searchsorted` cho cửa sổ (không lặp Python theo dòng — 2,77 triệu dòng) → **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: destination history features, batch and online`

### Task 5: Hàm đánh giá, ngưỡng, risk score

**Files:**
- Create: `src/fraud/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `pr_auc(y, p) -> float` (average_precision_score)
  - `recall_at_precision(y, p, min_precision=0.90) -> float`
  - `cost_optimal_threshold(y, p, amount, review_cost=REVIEW_COST) -> float` — quét ngưỡng trên các giá trị `p` duy nhất (tối đa 1.000 quantile), cost = Σ amount của FN + review_cost × số FP; trả ngưỡng cost nhỏ nhất
  - `precision_threshold(y, p, min_precision=0.95) -> float` — ngưỡng nhỏ nhất đạt precision ≥ mức; không đạt thì trả 1.0
  - `to_risk_score(p: float | np.ndarray) -> int | np.ndarray` = `round(p*1000)`, cắt về [0, 1000]
  - `decide(p: float, review_threshold: float, block_threshold: float) -> Literal["APPROVE","REVIEW","BLOCK"]`

- [ ] **Step 1: Test fail:**
  - `test_risk_score_bounds`: `to_risk_score(0.0)==0`, `to_risk_score(1.0)==1000`, `to_risk_score(0.1234)==123`
  - `test_decide_bands`: với review=0.3, block=0.8: 0.1→APPROVE, 0.3→REVIEW, 0.8→BLOCK
  - `test_cost_threshold_prefers_catching_big_fraud`: y=[1,0,0], p=[0.6,0.5,0.1], amount=[10000,1,1], review_cost=50 → ngưỡng ≤ 0.6 (bắt ca 10000) và > 0.5 (bỏ 1 FP)
  - `test_recall_at_precision_perfect`: p tách hoàn toàn → 1.0
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: evaluation metrics, cost-based threshold, risk score`

### Task 6: Pipeline train + MLflow + so sánh xử lý mất cân bằng

**Files:**
- Create: `src/fraud/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: Task 1, 3, 4, 5
- Produces:
  - `FEATURES = STATELESS_FEATURES + HISTORY_FEATURES + ["iso_score"]`
  - `build_dataset(df) -> pd.DataFrame` = lọc type → stateless → history (history tính trên **toàn bộ** dữ liệu đã lọc trước khi chia, vì đó là quá khứ có thật)
  - `run(data_path: Path, nrows: int | None, n_trials: int, model_dir: Path, report_dir: Path) -> dict` — CLI `python -m fraud.train [--nrows N] [--trials 30]`
  - Artifacts trong `model_dir`: `model.joblib` (LightGBM), `iso.joblib` (IsolationForest), `metadata.json` với khóa `features`, `review_threshold`, `block_threshold`, `metrics` (valid + test), `trained_at`
  - `reports/results.md`: bảng so sánh tất cả các lượt chạy trên **valid** + kết quả cuối trên **test**, kèm dòng luật `isFlaggedFraud`

Các lượt chạy (mỗi lượt là một MLflow run trong experiment `paysim-fraud`, log params + `valid_pr_auc`, `valid_recall_at_p90`):
1. `rule_isFlaggedFraud` (chỉ tính metric)
2. `logreg_baseline` (StandardScaler + LogisticRegression `class_weight="balanced"`)
3. `isolation_forest` (không giám sát, fit trên train với `contamination="auto"`; điểm = `-score_samples`); điểm này trở thành feature `iso_score` cho các lượt sau
4. `lgbm_none`, 5. `lgbm_scale_pos_weight` (= số âm / số dương), 6. `lgbm_smote` (SMOTE chỉ trên train, `sampling_strategy=0.1`)
7. `lgbm_optuna`: tune trên phương án tốt nhất của 4–6 theo `valid_pr_auc`; không gian: `num_leaves` 15–255, `learning_rate` 0.01–0.2 (log), `min_child_samples` 20–500, `feature_fraction` 0.5–1.0, `n_estimators` 200–1500 kèm early stopping 50 trên valid

Ngưỡng tính trên **valid**; test chỉ dùng một lần cho số liệu cuối.

- [ ] **Step 1: Test fail** `test_run_smoke(tmp_path)`: tạo CSV giả 3.000 dòng (có ~3% gian lận, đủ cột PaySim), chạy `run(data_path=<CSV giả>, nrows=None, n_trials=2, ...)` và `MLFLOW_TRACKING_URI=file:{tmp_path}/mlruns` → tồn tại `model.joblib`, `iso.joblib`, `metadata.json`; `0 <= review_threshold <= block_threshold <= 1`; `metadata["features"] == FEATURES`
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS
- [ ] **Step 5:** Chạy thử `python -m fraud.train --nrows 500000 --trials 5` để bắt lỗi nhanh, rồi chạy full `--trials 30`. Kiểm tra `mlflow ui` có đủ 7 run
- [ ] **Step 6:** Commit `feat: training pipeline with imbalance comparison, Optuna, MLflow`

### Task 7: Giải thích bằng SHAP

**Files:**
- Create: `src/fraud/explain.py`, `tests/test_explain.py`
- Modify: `src/fraud/train.py` — lưu `reports/shap_summary.png` sau khi train

**Interfaces:**
- Produces: `class Explainer`: `__init__(model)` (shap.TreeExplainer), `top_reasons(x: pd.DataFrame, k: int = 3) -> list[dict]` với mỗi dict `{"feature": str, "value": float, "impact": float}`, sắp theo `impact` giảm dần, chỉ lấy impact > 0 (đẩy về phía gian lận)

- [ ] **Step 1: Test fail** `test_top_reasons_picks_driving_feature`: LightGBM nhỏ train trên data giả mà nhãn = `f1 > 0.5` (f2, f3 nhiễu); với dòng `f1=0.9` → `reasons[0]["feature"] == "f1"`, `len(reasons) <= 3`
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS
- [ ] **Step 5:** Commit `feat: SHAP explanations`

### Task 8: FastAPI scoring service

**Files:**
- Create: `src/api/__init__.py`, `src/api/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `add_stateless_features`, `DestHistory`, `to_risk_score`, `decide`, `Explainer`, artifacts của Task 6
- Produces:
  - Biến môi trường `MODEL_DIR` (mặc định `config.MODEL_DIR`); `create_app(model_dir: Path) -> FastAPI`; `app = create_app(...)` ở module level
  - `Transaction` (Pydantic): `step: int ≥ 1`, `type: Literal["CASH_IN","CASH_OUT","DEBIT","PAYMENT","TRANSFER"]`, `amount: float > 0`, `nameOrig: str`, `oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest: float ≥ 0`, `nameDest: str`
  - `ScoreResponse`: `risk_score: int`, `probability: float`, `decision: str`, `reasons: list[dict]`, `latency_ms: float`
  - `POST /score`: type ngoài `FRAUD_TYPES` → `{risk_score: 0, probability: 0.0, decision: "APPROVE", reasons: [{"feature": "type", "value": 0, "impact": 0}]}`. Ngược lại: lấy history features → stateless → `iso_score` → model → score/decision/reasons; **sau** khi tính xong mới `history.update(...)`
  - `DestHistory` khởi tạo rỗng khi app start (ghi rõ ở README là hạn chế)
  - `GET /health` → `{"status": "ok", "model_loaded": bool, "model_trained_at": str | None}`
  - Model thiếu → app vẫn khởi động; `/score` trả 503

- [ ] **Step 1: Test fail** (fixture `model_dir` chạy `train.run` trên CSV giả như Task 6, scope session; dùng `fastapi.testclient.TestClient`):
  - `test_health_ok`: `model_loaded is True`
  - `test_score_fraud_type_returns_band`: TRANSFER hợp lệ → 200, `0 <= risk_score <= 1000`, `decision in {"APPROVE","REVIEW","BLOCK"}`, `len(reasons) <= 3`
  - `test_out_of_scope_type_approved`: `type="PAYMENT"` → 200, `risk_score == 0`, `decision == "APPROVE"`
  - `test_invalid_input_422`: `amount=-5` → 422; `type="BITCOIN"` → 422; `oldbalanceOrg=-1` → 422
  - `test_missing_model_503`: `create_app(tmp_path / "empty")` → `/health` `model_loaded is False`; `/score` → 503
  - `test_history_updates_between_calls`: gửi 2 lần cùng `nameDest`, step 5 rồi step 6 → lần 2 có `dest_txn_count_24h == 1` (expose qua `app.state.history` để test đọc)
- [ ] **Step 2:** FAIL → **Step 3:** Implement → **Step 4:** PASS
- [ ] **Step 5:** Chạy thật `uvicorn api.main:app --app-dir src` và gọi `/docs` thử 1 giao dịch
- [ ] **Step 6:** Commit `feat: FastAPI scoring service`

### Task 9: Giả lập luồng giao dịch + Docker

**Files:**
- Create: `scripts/simulate.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`

**Interfaces:**
- `python scripts/simulate.py --url http://localhost:8000 --n 1000` — lấy `n` dòng TRANSFER/CASH_OUT từ phần **test** (theo `time_split`), lấy mẫu sao cho có ít nhất 50 ca gian lận, gửi tuần tự theo `step`. In ra: bảng chéo `decision × isFraud`, số tiền gian lận đã chặn, latency p50/p95/p99
- `Dockerfile`: `python:3.12-slim`, cài requirements, copy `src/` và `models/`, `CMD uvicorn api.main:app --app-dir src --host 0.0.0.0 --port 8000`
- `docker-compose.yml`: service `api` (port 8000, healthcheck `/health`) và `mlflow` (`mlflow ui --backend-store-uri /mlruns --host 0.0.0.0`, port 5000, mount `./mlruns`)

- [ ] **Step 1:** `docker compose up --build -d`; `curl localhost:8000/health` → `model_loaded: true`; mở `localhost:5000` thấy experiment `paysim-fraud`
- [ ] **Step 2:** `python scripts/simulate.py --n 1000` → in đủ bảng + p95; ghi số liệu vào `reports/results.md`
- [ ] **Step 3:** Commit `feat: transaction simulator and Docker Compose`

### Task 10: README

**Files:**
- Create: `README.md`

Nội dung: bài toán + kết quả nổi bật ở đầu (model vs luật `isFlaggedFraud`: recall, precision, số tiền gian lận chặn được trên test, p95 latency); sơ đồ kiến trúc (mermaid); 3 phát hiện EDA; bảng so sánh xử lý mất cân bằng (copy từ `reports/results.md`); hình SHAP; lý do chia theo thời gian và không dùng Accuracy; **hạn chế trung thực** (PaySim là dữ liệu mô phỏng; feature `orig_balance_error` cực mạnh trên PaySim có thể không còn như vậy trên dữ liệu thật; history lưu trong RAM, chưa có feature store); cách chạy (venv, train, test, docker); Future work (Streamlit dashboard, drift với Evidently, CI, deploy cloud, anomaly cho dữ liệu chứng khoán).

- [ ] **Step 1:** Viết README, chạy lại toàn bộ `pytest -v` → tất cả PASS
- [ ] **Step 2:** Commit `docs: README with results and architecture`
