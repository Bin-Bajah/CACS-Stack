import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier

BASE_NAMES = ["lightgbm", "random_forest", "logistic_regression", "isolation_forest"]

def build_models(seed=11):
    return {
        "lightgbm": LGBMClassifier(
            n_estimators=400, num_leaves=31, learning_rate=.05,
            is_unbalance=True, random_state=seed, n_jobs=1, verbosity=-1),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=1,
            class_weight="balanced_subsample", random_state=seed, n_jobs=1),
        "logistic_regression": LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, class_weight="balanced"),
        "isolation_forest": IsolationForest(
            n_estimators=200, max_samples=256, contamination="auto",
            random_state=seed, n_jobs=1)
    }

def raw_score(model, X, name):
    if name == "isolation_forest":
        return -model.score_samples(X)
    p = model.predict_proba(X)[:, 1]
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))

def fit_base_models(Xa, ya, seed=11):
    models = build_models(seed)
    fitted = {}
    for name, model in models.items():
        if name == "isolation_forest":
            model.fit(Xa[np.asarray(ya) == 0])
        else:
            model.fit(Xa, ya)
        fitted[name] = model
    return fitted

def fit_platt(scores, y):
    # A one-dimensional logistic regression is the requested Platt scaler.
    cal = LogisticRegression(solver="lbfgs", max_iter=1000)
    cal.fit(np.asarray(scores).reshape(-1, 1), np.asarray(y).astype(int))
    return cal

def calibrated_probability(cal, scores):
    return cal.predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]

def competence_reference(Xa_scaled, Xb_scaled, yb, p_b, seed=11, max_legitimate=20000):
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(np.asarray(yb) == 1)
    legit = np.flatnonzero(np.asarray(yb) == 0)
    if len(fraud) == 0:
        raise ValueError("Part B has no fraud cases; competence cannot be estimated.")
    if len(legit) > max_legitimate:
        legit = rng.choice(legit, max_legitimate, replace=False)
    keep = np.sort(np.concatenate([fraud, legit]))
    # PCA is fitted on Part A only, as required.
    n_comp = min(16, Xa_scaled.shape[1], max(1, Xa_scaled.shape[0]-1))
    pca = PCA(n_components=n_comp, random_state=seed)
    pca.fit(Xa_scaled)
    Zref = pca.transform(Xb_scaled[keep])
    nn = NearestNeighbors(n_neighbors=min(50, len(keep)), n_jobs=1).fit(Zref)
    yref = np.asarray(yb)[keep]
    pref = {k: np.asarray(v)[keep] for k, v in p_b.items()}
    return pca, nn, Zref, yref, pref

def make_meta_features(X_scaled, base_prob, pca, nn, yref, pref, amount):
    Z = pca.transform(X_scaled)
    _, idx = nn.kneighbors(Z)
    y_nb = yref[idx]
    n0, n1 = (yref == 0).sum(), (yref == 1).sum()
    ratio = min(n0 / max(n1, 1), 100)
    w = np.where(y_nb == 1, ratio, 1.0)
    cols = [base_prob[k] for k in BASE_NAMES]
    lc_cols = []
    for k in BASE_NAMES:
        p_nb = pref[k][idx]
        lc = (w * (y_nb - p_nb) ** 2).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
        lc_cols.append(lc)
    probs = np.column_stack(cols)
    lcs = np.column_stack(lc_cols)
    disagreement = probs.std(axis=1)
    return np.column_stack([probs, lcs, disagreement, np.log1p(np.maximum(amount, 0))])
