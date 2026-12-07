import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_recall_curve
from lightgbm import LGBMClassifier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import make_round
from models import (candidate_models, create_model, raw_score, fit_platt, calibrated_probability,
                    competence_reference, make_meta_features, BASE_NAMES)
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "raw" / "ieee_cis"
RES = ROOT / "results" / "tuned"; PRED = RES / "predictions_ieee"; MOD = ROOT / "models" / "tuned"
for p in (RES, PRED, MOD): p.mkdir(parents=True, exist_ok=True)
SEED, CA = 11, 5.0
WIN = dict(time_col="TransactionDT", train_hours=56*24, gap_hours=7*24, test_hours=28*24, step_hours=28*24)

def load_ieee():
    def dt(path):
        s = pd.read_csv(path, nrows=100000)
        return {c: ("object" if not pd.api.types.is_numeric_dtype(s[c]) else "float32") for c in s.columns
                if c not in ("TransactionID", "TransactionDT", "isFraud")}
    tx = pd.read_csv(D / "train_transaction.csv", dtype=dt(D / "train_transaction.csv"))
    idn = pd.read_csv(D / "train_identity.csv", dtype=dt(D / "train_identity.csv"))
    assert tx.TransactionID.is_unique
    df = tx.merge(idn, on="TransactionID", how="left"); del tx, idn
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    df["hour"] = ((df.TransactionDT // 3600) % 24).astype("float32")
    df["dow"] = ((df.TransactionDT // 86400) % 7).astype("float32")
    return df

def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def wts(y, a):
    w = np.where(y == 1, np.maximum(a-CA, .01*CA), CA); return w/w.mean()
def f1_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    return 0.5 if len(th) == 0 else float(th[int(np.argmax(2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12)))])
def rec(rows, method, rnd, yt, prob, al, amt):
    r = evaluate(yt, prob, al)
    base = amt[yt == 1].sum(); tot = amt[(yt == 1) & (al == 0)].sum() + CA*al.sum()
    r.update(dataset="IEEE-CIS", method=method, seed=SEED, round=rnd, Ca=CA, total_cost=float(tot),
             savings=float((base-tot)/base) if base else 0.0, n_test=len(yt)); rows.append(r)

class Prep:
    def __init__(self, df, parts, drop):
        self.X = df.drop(columns=["TransactionID", "TransactionDT", "isFraud"] + [c for c in drop if c in df.columns])
        self.cat = [c for c in self.X.columns if not pd.api.types.is_numeric_dtype(self.X[c])]
        self.num = [c for c in self.X.columns if c not in self.cat]
        self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.enc.fit(self.X.iloc[parts.A][self.cat].astype(object))
        self.names = self.num + self.cat
    def full(self, idx):
        s = self.X.iloc[idx]
        return np.hstack([s[self.num].to_numpy(np.float32),
                          self.enc.transform(s[self.cat].astype(object)).astype(np.float32)])

def tune(df):
    parts = make_round(df, 0, **WIN)
    tr = np.concatenate([parts.A, parts.B, parts.C1, parts.C2])
    X0 = df.drop(columns=["TransactionID", "TransactionDT", "isFraud"])
    miss = X0.iloc[tr].isna().mean(); drop = list(miss[miss > .9].index)
    print("columns dropped (>90% missing):", len(drop), flush=True); del X0
    P = Prep(df, parts, drop); y = df.isFraud.to_numpy(int)
    FA, FB = P.full(parts.A), P.full(parts.B); yA, yB = y[parts.A], y[parts.B]
    print("Part A frauds", yA.sum(), "of", len(yA), "| Part B frauds", yB.sum(), "of", len(yB), flush=True)
    cand = candidate_models(SEED); sel = {}
    def run(name, Xa, Xb):
        best = (-1, None, None)
        for prm in cand[name]:
            m = create_model(name, prm, SEED)
            m.fit(Xa[yA == 0] if name == "isolation_forest" else Xa, *([] if name == "isolation_forest" else [yA]))
            s = average_precision_score(yB, raw_score(m, Xb, name))
            print(f"{name} {prm} -> Part B AUPRC {s:.4f}", flush=True)
            if s > best[0]: best = (s, prm, m)
        sel[name] = best[1]; return best[2]
    lgb = run("lightgbm", FA, FB)
    top = np.argsort(lgb.booster_.feature_importance("gain"))[::-1][:50]
    imp = SimpleImputer(strategy="median").fit(FA[:, top]); sc = StandardScaler().fit(imp.transform(FA[:, top]))
    RA, RB = sc.transform(imp.transform(FA[:, top])), sc.transform(imp.transform(FB[:, top]))
    for n in ("random_forest", "logistic_regression", "isolation_forest"): run(n, RA, RB)
    json.dump({"dataset": "IEEE-CIS", "tuning_round": 0, "tuning_seed": SEED, "selection_metric": "Part B AUPRC",
               "drop_cols": drop, "selected_parameters": sel}, open(ROOT/"results"/"ieee_tuned_parameters.json", "w"), indent=2)
    print("SELECTED:", json.dumps(sel, indent=1))

def run_round(df, rnd, cfg):
    prm, drop = cfg["selected_parameters"], cfg["drop_cols"]
    parts = make_round(df, rnd, **WIN); y = df.isFraud.to_numpy(int); amt = df.TransactionAmt.to_numpy(float)
    P = Prep(df, parts, drop)
    F = {k: P.full(getattr(parts, k)) for k in ("A", "B", "C1", "C2", "test")}
    yy = {k: y[getattr(parts, k)] for k in F}; aa = {k: amt[getattr(parts, k)] for k in F}
    t0 = time.perf_counter()
    lgb = create_model("lightgbm", prm["lightgbm"], SEED).fit(F["A"], yy["A"])
    top = np.argsort(lgb.booster_.feature_importance("gain"))[::-1][:50]
    imp = SimpleImputer(strategy="median").fit(F["A"][:, top]); sc = StandardScaler().fit(imp.transform(F["A"][:, top]))
    R = {k: sc.transform(imp.transform(v[:, top])) for k, v in F.items()}
    bm = {"lightgbm": lgb}
    for n in ("random_forest", "logistic_regression"): bm[n] = create_model(n, prm[n], SEED).fit(R["A"], yy["A"])
    bm["isolation_forest"] = create_model("isolation_forest", prm["isolation_forest"], SEED).fit(R["A"][yy["A"] == 0])
    X_of = lambda n, k: F[k] if n == "lightgbm" else R[k]
    cal = {n: fit_platt(raw_score(m, X_of(n, "B"), n), yy["B"]) for n, m in bm.items()}
    pr = {k: {n: calibrated_probability(cal[n], raw_score(m, X_of(n, k), n)) for n, m in bm.items()} for k in F}
    pca, nn, Zref, yref, pref = competence_reference(R["A"], R["B"], yy["B"], pr["B"], seed=SEED)
    M = {k: make_meta_features(R[k], pr[k], pca, nn, yref, pref, aa[k]) for k in ("C1", "C2", "test")}
    mk = lambda: LGBMClassifier(num_leaves=15, max_depth=4, n_estimators=300, learning_rate=.05, min_child_samples=50,
                                reg_lambda=1.0, random_state=SEED, n_jobs=1, verbosity=-1)
    def meta_fit(cols, weighted):
        m = mk(); sw = wts(yy["C1"], aa["C1"]) if weighted else None
        m.fit(M["C1"][:, cols], yy["C1"], sample_weight=sw)
        c = fit_platt(logit(m.predict_proba(M["C2"][:, cols])[:, 1]), yy["C2"])
        pc2 = calibrated_probability(c, logit(m.predict_proba(M["C2"][:, cols])[:, 1]))
        pt = calibrated_probability(c, logit(m.predict_proba(M["test"][:, cols])[:, 1]))
        return m, c, pc2, pt
    allc = list(range(10))
    meta, mcal, p0C2, p0 = meta_fit(allc, True)
    train_s = time.perf_counter() - t0
    yt, at = yy["test"], aa["test"]; rows = []; out = {}
    cost_al = lambda p: (p*at > CA).astype(int)
    out["V0_CACS_Stack"] = (p0, cost_al(p0))
    out["V2_F1_Threshold"] = (p0, (p0 >= f1_thr(yy["C2"], p0C2)).astype(int))
    _, _, _, p1 = meta_fit([0, 1, 2, 3, 8, 9], True); out["V1_No_Competence"] = (p1, cost_al(p1))
    _, _, _, p3 = meta_fit(allc, False); out["V3_No_Cost_Weights"] = (p3, cost_al(p3))
    PC = {k: np.column_stack([pr[k][n] for n in BASE_NAMES]) for k in ("C1", "C2", "test")}
    for name, w in (("S_Stack", False), ("CS_Stack", True)):
        m = LogisticRegression(max_iter=2000, random_state=SEED)
        m.fit(PC["C1"], yy["C1"], **({"sample_weight": wts(yy["C1"], aa["C1"])} if w else {}))
        r2 = m.predict_proba(PC["C2"])[:, 1]; c = fit_platt(logit(r2), yy["C2"])
        p = calibrated_probability(c, logit(m.predict_proba(PC["test"])[:, 1]))
        out[name] = (p, cost_al(p) if w else (p >= f1_thr(yy["C2"], calibrated_probability(c, logit(r2)))).astype(int))
    lg = LGBMClassifier(**prm["lightgbm"], random_state=SEED, n_jobs=1, verbosity=-1)
    lg.fit(np.vstack([F["A"], F["B"], F["C1"]]), np.concatenate([yy["A"], yy["B"], yy["C1"]]))
    l2, lt = lg.predict_proba(F["C2"])[:, 1], lg.predict_proba(F["test"])[:, 1]
    c = fit_platt(logit(l2), yy["C2"]); pl = calibrated_probability(c, logit(lt))
    out["LightGBM_Alone_Cost_Rule"] = (pl, cost_al(pl))
    out["LightGBM_Alone_F1"] = (lt, (lt >= f1_thr(yy["C2"], l2)).astype(int))
    for k, (p, al) in out.items(): rec(rows, k, rnd, yt, p, al, at)
    for r in rows: r["train_seconds_v0"] = train_s
    pd.DataFrame(rows).to_csv(RES / f"ieee_round{rnd}_seed{SEED}.csv", index=False)
    np.savez_compressed(PRED / f"preds_round{rnd}_seed{SEED}.npz", y=yt, amount=at,
        **{f"{k}__prob": v[0] for k, v in out.items()}, **{f"{k}__alerts": v[1] for k, v in out.items()})
    joblib.dump(dict(imputer=imp, scaler=sc, encoder=P.enc, top=top, names=P.names, drop_cols=drop, base_models=bm,
        base_calibrators=cal, pca=pca, neighbors=nn, yref=yref, pref=pref, meta=meta, meta_calibrator=mcal),
        MOD / f"cacs_ieee_round{rnd}_seed{SEED}.joblib")
    print(f"round {rnd} done | test n={len(yt)} frauds={yt.sum()} | train_seconds={train_s:.0f}", flush=True)
    print(pd.DataFrame(rows)[["method", "auprc", "precision", "recall", "total_cost", "savings"]].round(4).to_string(index=False), flush=True)

if __name__ == "__main__":
    df = load_ieee()
    print("rows", len(df), "frauds", int(df.isFraud.sum()), "cols", df.shape[1], flush=True)
    if sys.argv[1] == "tune": tune(df)
    else:
        cfg = json.load(open(ROOT / "results" / "ieee_tuned_parameters.json"))
        for r in ([int(a) for a in sys.argv[2:]] or range(4)): run_round(df, r, cfg)

