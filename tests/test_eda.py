from fraud.config import SQL_PATH
from fraud.eda import run_eda
from conftest import make_paysim

EXPECTED = {
    "fraud_by_type",
    "fraud_by_hour",
    "amount_quantiles_fraud_vs_normal",
    "rule_baseline",
    "orig_balance_emptied",
    "dest_reuse",
    "feature_signal",
}


def test_run_eda_returns_named_frames(tmp_path):
    csv = tmp_path / "tx.csv"
    make_paysim(n=20, fraud_rate=0.3).to_csv(csv, index=False)
    results = run_eda(csv, SQL_PATH)
    assert {name for name, _ in results} == EXPECTED
    for _, frame in results:
        assert len(frame) > 0
