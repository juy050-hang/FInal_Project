"""Validate the dataset and stratified split invariants."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

records = pd.read_csv(Path(__file__).with_name("titanic.csv"))
assert len(records) == 891
assert set(records.survived.unique()) == {0, 1}
assert records.survived.sum() == 342
assert records.age.isna().sum() == 177
assert not records[["survived", "fare", "sibsp", "parch", "pclass", "sex"]].isna().any().any()
assert set(records.pclass.unique()) == {1, 2, 3}
assert set(records.sex.unique()) == {"male", "female"}
y = records.survived.to_numpy()
for seed in range(10):
    train, hold = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=.5, stratify=y[hold], random_state=seed)
    assert tuple(map(len, (train, val, test))) == (534, 178, 179)
    assert len(set(train) | set(val) | set(test)) == len(y)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    for part in (train, val, test):
        assert abs(y[part].mean() - y.mean()) < .01
    order = np.random.default_rng(seed).permutation(len(train))
    previous = set()
    for rate, expected in zip([0, .05, .1, .2, .3], [0, 27, 53, 107, 160]):
        noisy = y[train].copy()
        noisy[order[:round(rate * len(train))]] ^= 1
        changed = set(np.flatnonzero(noisy != y[train]))
        assert len(changed) == expected and previous <= changed
        previous = changed
    if seed == 0:
        assert 513 in test
print("PASS: dataset, split disjointness, stratification, and nested noise.")
