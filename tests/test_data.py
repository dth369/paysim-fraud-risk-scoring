from fraud.data import filter_fraud_types, time_split


def test_filter_keeps_only_fraud_types(paysim):
    out = filter_fraud_types(paysim)
    assert set(out["type"]) <= {"TRANSFER", "CASH_OUT"}
    assert len(out) == paysim["type"].isin(["TRANSFER", "CASH_OUT"]).sum()


def test_time_split_no_step_overlap(paysim):
    train, valid, test = time_split(paysim)
    assert train.step.max() < valid.step.min()
    assert valid.step.max() < test.step.min()


def test_time_split_preserves_rows(paysim):
    train, valid, test = time_split(paysim)
    assert len(train) + len(valid) + len(test) == len(paysim)
