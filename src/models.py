
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier

BASE_NAMES = [
    "lightgbm",
    "random_forest",
    "logistic_regression",
    "isolation_forest"
]


def candidate_models(seed=11):
    """Approved hyperparameter candidates from the methodology."""
    return {
        "lightgbm": [
            {"n_estimators": 400, "num_leaves": leaves,
             "learning_rate": rate}
            for leaves in [31, 63]
            for rate in [0.05, 0.1]
        ],
        "random_forest": [
            {"n_estimators": 200, "max_depth": depth,
             "min_samples_leaf": leaf}
            for depth in [10, None]
            for leaf in [1, 5]
        ],
        "logistic_regression": [
            {"C": c, "solver": "lbfgs", "max_iter": 2000}
            for c in [0.1, 1, 10]
        ],
        "isolation_forest": [
            {"n_estimators": 200, "max_samples": samples}
            for samples in [256, 1024]
        ]
    }


def create_model(name, params, seed=11):
    params = dict(params)

    if name == "lightgbm":
        return LGBMClassifier(
            **params, is_unbalance=True,
            random_state=seed, n_jobs=1, verbosity=-1
        )

    if name == "random_forest":
        return RandomForestClassifier(
            **params, class_weight="balanced_subsample",
            random_state=seed, n_jobs=1
        )

    if name == "logistic_regression":
        return LogisticRegression(
            **params, class_weight="balanced"
        )

    if name == "isolation_forest":
        return IsolationForest(
            **params, contamination="auto",
            random_state=seed, n_jobs=1
        )

    raise ValueError(f"Unknown model: {name}")


def tune_base_models(Xa, ya, Xb, yb, seed=11):
    """Select each base learner's settings using Part B AUPRC."""
    candidates = candidate_models(seed)
    selected = {}

    ya = np.asarray(ya).astype(int)
    yb = np.asarray(yb).astype(int)

    if len(np.unique(yb)) < 2:
        raise ValueError("Part B must contain both classes for AUPRC tuning.")

    for name in BASE_NAMES:
        best_score = -np.inf
        best_params = None

        for params in candidates[name]:
            model = create_model(name, params, seed)

            if name == "isolation_forest":
                model.fit(Xa[ya == 0])
            else:
                model.fit(Xa, ya)

            scores = raw_score(model, Xb, name)
            score = average_precision_score(yb, scores)

            print(f"{name}: {params} -> Part B AUPRC={score:.6f}")

            if score > best_score:
                best_score = score
                best_params = dict(params)

        selected[name] = best_params
        print(f"SELECTED {name}: {best_params} (AUPRC={best_score:.6f})")

    return selected


def build_models(seed=11, selected_params=None):
    selected_params = selected_params or {}
    defaults = {
        "lightgbm": {
            "n_estimators": 400, "num_leaves": 31,
            "learning_rate": 0.05
        },
        "random_forest": {
            "n_estimators": 200, "max_depth": 10,
            "min_samples_leaf": 1
        },
        "logistic_regression": {
            "C": 1.0, "solver": "lbfgs", "max_iter": 2000
        },
        "isolation_forest": {
            "n_estimators": 200, "max_samples": 256
        }
    }

    return {
        name: create_model(
            name, selected_params.get(name, defaults[name]), seed
        )
        for name in BASE_NAMES
    }


def raw_score(model, X, name):
    if name == "isolation_forest":
        return -model.score_samples(X)

    p = model.predict_proba(X)[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_base_models(Xa, ya, seed=11, selected_params=None):
    models = build_models(seed, selected_params)
    fitted = {}

    for name, model in models.items():
        if name == "isolation_forest":
            model.fit(Xa[np.asarray(ya) == 0])
        else:
            model.fit(Xa, ya)
        fitted[name] = model

    return fitted


def fit_platt(scores, y):
    cal = LogisticRegression(solver="lbfgs", max_iter=1000)
    cal.fit(
        np.asarray(scores).reshape(-1, 1),
        np.asarray(y).astype(int)
    )
    return cal


def calibrated_probability(cal, scores):
    return cal.predict_proba(
        np.asarray(scores).reshape(-1, 1)
    )[:, 1]


def competence_reference(
    Xa_scaled, Xb_scaled, yb, p_b,
    seed=11, max_legitimate=20000
):
    rng = np.random.default_rng(seed)

    yb = np.asarray(yb).astype(int)
    fraud = np.flatnonzero(yb == 1)
    legit = np.flatnonzero(yb == 0)

    if len(fraud) == 0:
        raise ValueError("Part B has no fraud cases.")

    if len(fraud) + min(len(legit), max_legitimate) < 50:
        raise ValueError(
            "Fewer than 50 reference transactions are available."
        )

    if len(legit) > max_legitimate:
        legit = rng.choice(
            legit, max_legitimate, replace=False
        )

    keep = np.sort(np.concatenate([fraud, legit]))

    pca = PCA(n_components=16, random_state=seed)
    pca.fit(Xa_scaled)

    Zref = pca.transform(Xb_scaled[keep])

    nn = NearestNeighbors(
        n_neighbors=50,
        n_jobs=1
    )
    nn.fit(Zref)

    yref = yb[keep]
    pref = {
        k: np.asarray(v)[keep]
        for k, v in p_b.items()
    }

    return pca, nn, Zref, yref, pref


def make_meta_features(
    X_scaled, base_prob, pca, nn, yref, pref, amount
):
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
        lc = (
            (w * (y_nb - p_nb) ** 2).sum(axis=1)
            / np.maximum(w.sum(axis=1), 1e-12)
        )
        lc_cols.append(lc)

    probs = np.column_stack(cols)
    lcs = np.column_stack(lc_cols)
    disagreement = probs.std(axis=1)

    return np.column_stack([
        probs, lcs, disagreement,
        np.log1p(np.maximum(amount, 0))
    ])
