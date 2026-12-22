"""Transaction-monitoring dashboard on top of the scoring API.

Run:  streamlit run dashboard/app.py      (env API_URL, default http://localhost:8000)
"""
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.client import ApiClient, ApiUnavailable  # noqa: E402
from dashboard.formatting import decision_label, format_reasons  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000")
SERIES_1 = "#257de0"  # categorical slot 1 (validated default palette)
STATUS = {"ok": "#0aac23", "warn": "#fbb315", "drift": "#dc3c3d"}  # reserved status colors
STATUS_LABEL = {"ok": "✅ ổn định", "warn": "⚠️ cần theo dõi", "drift": "⛔ drift"}

st.set_page_config(page_title="Fraud monitoring", page_icon="🛡️", layout="wide")
api = ApiClient(API_URL)


def guarded(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ApiUnavailable as e:
        st.error(f"{e}\n\nKiểm tra API đang chạy và biến môi trường `API_URL`.")
        st.stop()


st.title("🛡️ Giám sát giao dịch — Fraud Risk Scoring")
health = guarded(api.health)
st.caption(f"API `{API_URL}` · model huấn luyện lúc {health.get('model_trained_at') or 'chưa có model'} · "
           f"lịch sử {health.get('history_destinations', 0):,} tài khoản nhận")

tab_overview, tab_queue, tab_score, tab_drift = st.tabs(
    ["Tổng quan", "Hàng đợi xử lý", "Chấm điểm thử", "Drift"])


@st.fragment(run_every=5)
def overview() -> None:
    s = guarded(api.stats)
    c = st.columns(5)
    c[0].metric("Giao dịch đã chấm điểm", f"{s['total']:,}")
    c[1].metric("Tỷ lệ gắn cờ", f"{s['flag_rate']:.2%}")
    c[2].metric("⛔ BLOCK", f"{s['by_decision']['BLOCK']:,}")
    c[3].metric("⚠️ REVIEW", f"{s['by_decision']['REVIEW']:,}")
    c[4].metric("Độ trễ p95", f"{s['p95_latency_ms']:.1f} ms" if s["p95_latency_ms"] is not None else "—")

    if not s["by_step"]:
        st.info("Chưa có giao dịch nào. Chạy `python scripts/simulate.py` để bắn giao dịch vào API.")
        return
    by_step = pd.DataFrame(s["by_step"])
    by_step["flag_rate"] = by_step["flagged"] / by_step["total"]
    hover = alt.selection_point(fields=["step"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(by_step).encode(
        x=alt.X("step:Q", title="Step (giờ mô phỏng)", axis=alt.Axis(grid=False, tickMinStep=1)),
        y=alt.Y("flag_rate:Q", title="Tỷ lệ gắn cờ", axis=alt.Axis(format="%", gridColor="#e7e7e7")),
    )
    line = base.mark_line(color=SERIES_1, strokeWidth=2, interpolate="monotone")
    points = base.mark_circle(color=SERIES_1, size=80).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("step:Q", title="Step"), alt.Tooltip("total:Q", title="Giao dịch", format=","),
                 alt.Tooltip("flagged:Q", title="Gắn cờ", format=","),
                 alt.Tooltip("flag_rate:Q", title="Tỷ lệ", format=".2%")],
    ).add_params(hover)
    st.subheader("Tỷ lệ giao dịch bị gắn cờ (REVIEW + BLOCK) theo giờ")
    st.altair_chart((line + points).properties(height=280), width="stretch")
    with st.expander("Bảng số liệu"):
        st.dataframe(by_step.rename(columns={"step": "Step", "total": "Giao dịch", "flagged": "Gắn cờ",
                                             "flag_rate": "Tỷ lệ"}), hide_index=True, width="stretch")


@st.fragment(run_every=5)
def queue() -> None:
    choice = st.radio("Hiển thị", ["REVIEW + BLOCK", "BLOCK", "REVIEW", "Tất cả"], horizontal=True)
    if choice == "REVIEW + BLOCK":
        rows = guarded(api.decisions, 200, "BLOCK") + guarded(api.decisions, 200, "REVIEW")
        rows.sort(key=lambda r: r["id"], reverse=True)
    else:
        rows = guarded(api.decisions, 200, None if choice == "Tất cả" else choice)
    if not rows:
        st.info("Hàng đợi trống.")
        return
    df = pd.DataFrame(rows)
    table = pd.DataFrame({
        "Thời điểm": pd.to_datetime(df["ts"]).dt.strftime("%H:%M:%S"),
        "Step": df["step"], "Loại": df["type"], "Số tiền": df["amount"],
        "Tài khoản nhận": df["nameDest"], "Điểm rủi ro": df["risk_score"],
        "Quyết định": df["decision"].map(decision_label),
        "Lý do (SHAP, log-odds)": df["reasons"].map(format_reasons),
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Số tiền": st.column_config.NumberColumn(format="%,.0f"),
        "Điểm rủi ro": st.column_config.ProgressColumn(min_value=0, max_value=1000, format="%d"),
    })


def score_form() -> None:
    with st.form("score"):
        c = st.columns(3)
        tx = {
            "step": c[0].number_input("step", min_value=1, value=400),
            "type": c[1].selectbox("type", ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]),
            "amount": c[2].number_input("amount", min_value=0.01, value=181.0),
            "nameOrig": c[0].text_input("nameOrig", "C_demo_sender"),
            "oldbalanceOrg": c[1].number_input("oldbalanceOrg", min_value=0.0, value=181.0),
            "newbalanceOrig": c[2].number_input("newbalanceOrig", min_value=0.0, value=0.0),
            "nameDest": c[0].text_input("nameDest", "C_demo_new_dest"),
            "oldbalanceDest": c[1].number_input("oldbalanceDest", min_value=0.0, value=0.0),
            "newbalanceDest": c[2].number_input("newbalanceDest", min_value=0.0, value=0.0),
        }
        submitted = st.form_submit_button("Chấm điểm")
    if submitted:
        r = guarded(api.score, tx)
        c = st.columns(3)
        c[0].metric("Điểm rủi ro", r["risk_score"])
        c[1].metric("Quyết định", decision_label(r["decision"]))
        c[2].metric("Độ trễ", f"{r['latency_ms']:.1f} ms")
        st.write("**Lý do:**", format_reasons(r["reasons"]))


def drift() -> None:
    d = guarded(api.drift)
    if d["status"] == "insufficient_data":
        st.info(f"Cần ít nhất 500 giao dịch TRANSFER/CASH_OUT để đo drift (hiện có {d['n']}).")
        return
    if d["status"] == "no_reference":
        st.info("Model chưa có mẫu tham chiếu (reference.joblib). Chạy lại `python -m fraud.train`.")
        return
    st.markdown(f"**Trạng thái chung: {STATUS_LABEL[d['status']]}** · so sánh {d['n']:,} giao dịch gần nhất "
                "với mẫu tham chiếu từ tập valid · PSI < 0.1 ổn định, 0.1–0.25 cần theo dõi, > 0.25 drift")
    df = pd.DataFrame(d["features"])
    df["Trạng thái"] = df["status"].map(STATUS_LABEL)
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("feature:N", sort="-x", title=None),
        x=alt.X("psi:Q", title="PSI", axis=alt.Axis(gridColor="#e7e7e7")),
        color=alt.Color("status:N", scale=alt.Scale(domain=list(STATUS), range=list(STATUS.values())),
                        legend=alt.Legend(title="Trạng thái", labelExpr="{'ok':'ổn định','warn':'cần theo dõi','drift':'drift'}[datum.label]")),
        tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("psi:Q", title="PSI", format=".3f"),
                 alt.Tooltip("Trạng thái:N")],
    )
    rules = alt.Chart(pd.DataFrame({"x": [0.1, 0.25]})).mark_rule(strokeDash=[4, 4], color="#666666").encode(x="x:Q")
    st.altair_chart((bars + rules).properties(height=28 * len(df) + 40), width="stretch")
    st.dataframe(df[["feature", "psi", "Trạng thái"]].rename(columns={"feature": "Feature", "psi": "PSI"}),
                 hide_index=True, width="stretch")


with tab_overview:
    overview()
with tab_queue:
    queue()
with tab_score:
    score_form()
with tab_drift:
    drift()
