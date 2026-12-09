import pandas as pd

from craei.review import fingerprint as fp


def test_fingerprint_detects_a_changed_number_a_new_column_and_a_dropped_row():
    df = pd.DataFrame({"a": [1.0, 2.0, None], "b": ["x", "y", "x"], "c": [True, False, True]})
    base = fp.fingerprint(df, "t")
    assert base.set_index("column").loc["a", "value"] == 3.0 and base.set_index("column").loc["b", "value"] == 2.0
    assert base.set_index("column").loc["c", "value"] == 2.0 and base.set_index("column").loc["a", "n_nan"] == 1
    assert not any(fp.compare(base, fp.fingerprint(df, "t")).values())
    changed = df.assign(a=[1.0, 2.5, None])
    assert fp.compare(base, fp.fingerprint(changed, "t"))["t"][0].startswith("a:")
    assert fp.compare(base, fp.fingerprint(df.assign(d=1), "t"))["t"] == ["d: not in the fingerprint"]
    assert fp.compare(base, fp.fingerprint(df.iloc[:2], "t"))["t"]


def test_tolerance_is_relative():
    a = fp.fingerprint(pd.DataFrame({"x": [1e6, 1.0]}), "t")
    b = fp.fingerprint(pd.DataFrame({"x": [1e6 + 1e-4, 1.0]}), "t")
    assert not any(fp.compare(a, b).values())
