import numpy as np
import pandas as pd
from src.splits import make_round


def toy_data():
    # 48 hours of transactions, one transaction every minute
    t = np.arange(0, 48 * 3600, 60, dtype=float)
    return pd.DataFrame({"Time": t})


def test_six_ulb_rounds_are_disjoint_and_chronological():
    df = toy_data()

    for r in range(6):
        p = make_round(df, r)

        train = np.concatenate([p.A, p.B, p.C1, p.C2])
        all_parts = np.concatenate(
            [p.A, p.B, p.C1, p.C2, p.gap, p.test]
        )

        # No row is reused within the same round
        assert len(all_parts) == len(np.unique(all_parts))

        # Training always precedes testing
        assert df.Time.iloc[train].max() < df.Time.iloc[p.test].min()

        # Exact 24-hour training and 4-hour test windows
        assert len(train) == 24 * 60
        assert len(p.test) == 4 * 60

        # Correct rolling window boundaries
        expected_train_start = r * 4 * 3600
        expected_train_end = expected_train_start + 24 * 3600
        expected_test_start = expected_train_end

        assert df.Time.iloc[train].min() == expected_train_start
        assert df.Time.iloc[train].max() == expected_train_end - 60
        assert df.Time.iloc[p.test].min() == expected_test_start
        assert df.Time.iloc[p.test].max() == expected_test_start + 4 * 3600 - 60

        # ULB has a zero-hour gap
        assert len(p.gap) == 0


def test_parts_cover_training_window():
    df = toy_data()
    p = make_round(df, 0)

    assert len(p.A) == 864
    assert len(p.B) == 288
    assert len(p.C1) == 216
    assert len(p.C2) == 72

    assert (
        len(p.A) + len(p.B) + len(p.C1) + len(p.C2)
        == 24 * 60
    )

    # Partitions must remain in chronological order
    assert df.Time.iloc[p.A].max() < df.Time.iloc[p.B].min()
    assert df.Time.iloc[p.B].max() < df.Time.iloc[p.C1].min()
    assert df.Time.iloc[p.C1].max() < df.Time.iloc[p.C2].min()