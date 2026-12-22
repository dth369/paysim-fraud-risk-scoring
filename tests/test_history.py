import numpy as np
import pandas as pd

from fraud.history import HISTORY_FEATURES, DestHistory, add_history_features_batch


def frame(rows):
    return pd.DataFrame(rows, columns=["step", "nameDest", "amount"])


def test_feature_names():
    assert HISTORY_FEATURES == ["dest_txn_count_24h", "dest_amount_sum_24h", "dest_seen_before"]


def test_batch_window_excludes_current_and_same_step():
    df = frame([(1, "D1", 100.0), (1, "D1", 50.0), (10, "D1", 20.0), (30, "D1", 5.0), (10, "D2", 7.0)])
    out = add_history_features_batch(df)
    # same step never counts: both step-1 rows see nothing
    assert out.loc[0, "dest_txn_count_24h"] == 0 and out.loc[0, "dest_seen_before"] == 0
    assert out.loc[1, "dest_txn_count_24h"] == 0
    # step 10 sees the two step-1 rows
    assert out.loc[2, "dest_txn_count_24h"] == 2
    assert out.loc[2, "dest_amount_sum_24h"] == 150.0
    assert out.loc[2, "dest_seen_before"] == 1
    # step 30: window is [6, 29] so only step 10 counts, but D1 was seen before
    assert out.loc[3, "dest_txn_count_24h"] == 1
    assert out.loc[3, "dest_amount_sum_24h"] == 20.0
    assert out.loc[3, "dest_seen_before"] == 1
    # other destination is independent
    assert out.loc[4, "dest_txn_count_24h"] == 0 and out.loc[4, "dest_seen_before"] == 0


def test_batch_keeps_row_order_and_input():
    df = frame([(5, "B", 1.0), (2, "A", 2.0), (3, "B", 3.0)])
    before = df.copy()
    out = add_history_features_batch(df)
    pd.testing.assert_frame_equal(df, before)
    assert list(out.index) == list(df.index)
    assert out.loc[0, "dest_txn_count_24h"] == 1  # (5, B) sees (3, B)


def test_unseen_dest_online_is_zero():
    assert DestHistory().features("NEW", 5) == {
        "dest_txn_count_24h": 0, "dest_amount_sum_24h": 0.0, "dest_seen_before": 0,
    }


def test_online_matches_batch():
    rng = np.random.default_rng(42)
    n = 500
    df = frame(list(zip(
        np.sort(rng.integers(1, 101, n)),
        rng.choice([f"D{i}" for i in range(20)], n),
        rng.uniform(1, 1000, n).round(2),
    )))
    batch = add_history_features_batch(df)

    hist = DestHistory()
    online = []
    for _, group in df.groupby("step", sort=True):
        online += [hist.features(d, s) for s, d in zip(group.step, group.nameDest)]
        for s, d, a in zip(group.step, group.nameDest, group.amount):
            hist.update(d, s, a)
    online = pd.DataFrame(online, index=df.index)[HISTORY_FEATURES]
    assert np.allclose(online.to_numpy(float), batch[HISTORY_FEATURES].to_numpy(float))


def test_batch_works_with_load_raw_dtypes():
    # load_raw gives nameDest "string" and step int32
    df = frame([(1, "D1", 100.0), (10, "D1", 20.0)]).astype({"nameDest": "string", "step": "int32"})
    out = add_history_features_batch(df)
    assert out["dest_txn_count_24h"].tolist() == [0, 1]


def test_from_frame_matches_batch_for_next_steps():
    rng = np.random.default_rng(7)
    n = 600
    df = frame(list(zip(
        np.sort(rng.integers(1, 81, n)),
        rng.choice([f"D{i}" for i in range(30)], n),
        rng.uniform(1, 1000, n).round(2),
    )))
    batch = add_history_features_batch(df)
    hist = DestHistory.from_frame(df[df.step <= 60])
    nxt = df[df.step == df.step[df.step > 60].min()]
    online = pd.DataFrame([hist.features(d, s) for s, d in zip(nxt.step, nxt.nameDest)], index=nxt.index)
    assert np.allclose(online[HISTORY_FEATURES].to_numpy(float), batch.loc[nxt.index, HISTORY_FEATURES].to_numpy(float))
