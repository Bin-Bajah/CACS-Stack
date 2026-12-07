import itertools
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier
from data_utils import load_ulb, feature_columns
from splits import make_round

df = load_ulb()
parts = make_round(df, 0)
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()

imp, sc = SimpleImputer(strategy="median"), StandardScaler()
Xa = sc.fit_transform(imp.fit_transform(X.iloc[parts.A]))
Xb = sc.transform(imp.transform(X.iloc[parts.B]))
ya, yb = y[parts.A], y[parts.B]
print("Part A frauds:", int(ya.sum()), "of", len(ya), "| Part B frauds:", int(yb.sum()), "of", len(yb))

for unbal in (False, True):
    for nl, lr in itertools.product((31, 63), (0.05, 0.1)):
        m = LGBMClassifier(n_estimators=400, num_leaves=nl, learning_rate=lr,
                           is_unbalance=unbal, random_state=11, n_jobs=4, verbosity=-1)
        m.fit(Xa, ya)
        print(f"is_unbalance={unbal!s:5} leaves={nl} lr={lr}  PartB AUPRC={average_precision_score(yb, m.predict_proba(Xb)[:,1]):.4f}")

rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=11, n_jobs=4).fit(Xa, ya)
print("RF reference PartB AUPRC:", round(average_precision_score(yb, rf.predict_proba(Xb)[:,1]), 4))
