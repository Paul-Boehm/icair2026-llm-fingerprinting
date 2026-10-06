"""Random Forest Gini importance by feature group on the deduplicated bags (mean over 5 folds x 2 repeats)."""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from classify import make_bags
from common import OUT, load

df = load()
GROUPS = [("first_10_numbers", 100), ("repetition_coefficient", 1), ("average_same_number_distance", 1),
          ("number_frequency", 10), ("number_pair_frequency", 100)]
bounds, start = {}, 0
for g, n in GROUPS:
    bounds[g] = (start, start + n)
    start += n

res = {}
for L, S in [(50, 1), (15, 5), (25, 5)]:
    acc = {g: [] for g, _ in GROUPS}
    for rep in range(2):
        seed = 1000 + rep
        Xf, _, y, _ = make_bags(df, L, S, seed, True, need_features=True)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, _ in skf.split(Xf, y):
            rf = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1, max_features="sqrt").fit(Xf[tr], y[tr])
            imp = rf.feature_importances_
            for g, (a, b) in bounds.items():
                acc[g].append(float(imp[a:b].sum()))
        print(f"L={L} S={S} rep={rep} done", flush=True)
    res[f"L{L}_S{S}"] = {g: float(np.mean(v)) for g, v in acc.items()}
    print(res[f"L{L}_S{S}"], flush=True)
json.dump(res, open(OUT / "rf_group_importance.json", "w"), indent=1)

