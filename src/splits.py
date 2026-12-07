from dataclasses import dataclass
import numpy as np

@dataclass
class RoundParts:
    A: np.ndarray
    B: np.ndarray
    C1: np.ndarray
    C2: np.ndarray
    test: np.ndarray
    gap: np.ndarray

def make_round(data, round_number, time_col="Time",
               train_hours=24, gap_hours=0, test_hours=4, step_hours=4):
    """Fixed-width rolling-origin split. Round 0 tests immediately after first train window."""
    if round_number < 0:
        raise ValueError("round_number must be >= 0")
    t = data[time_col].to_numpy(dtype=float)
    origin = float(np.nanmin(t))
    train_end = origin + train_hours * 3600 + round_number * step_hours * 3600
    train_start = train_end - train_hours * 3600
    gap_end = train_end + gap_hours * 3600
    test_end = gap_end + test_hours * 3600

    train = np.flatnonzero((t >= train_start) & (t < train_end))
    gap = np.flatnonzero((t >= train_end) & (t < gap_end))
    test = np.flatnonzero((t >= gap_end) & (t < test_end))
    if len(train) < 100 or len(test) == 0:
        raise ValueError(f"Round {round_number}: insufficient rows (train={len(train)}, test={len(test)}). "
                         "Check dataset time coverage and round settings.")
    # Preserve chronological order, split the training window consecutively.
    n = len(train)
    a_end, b_end, c1_end = int(n*.60), int(n*.80), int(n*.95)
    parts = RoundParts(train[:a_end], train[a_end:b_end],
                       train[b_end:c1_end], train[c1_end:],
                       test, gap)
    validate_round(data, parts, time_col, gap_end)
    return parts

def validate_round(data, parts, time_col, gap_end):
    arrays = [parts.A, parts.B, parts.C1, parts.C2, parts.gap, parts.test]
    nonempty = [x for x in arrays if len(x)]
    joined = np.concatenate(nonempty)
    assert len(joined) == len(np.unique(joined)), "A row appears in multiple split parts"
    train_idx = np.concatenate([parts.A, parts.B, parts.C1, parts.C2])
    t = data[time_col].to_numpy(dtype=float)
    assert np.all(t[train_idx] < gap_end), "Training row occurs after gap end"
    if len(parts.test):
        assert np.all(t[parts.test] >= gap_end), "Test row occurs before gap end"
