import io, sys
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
RES, APP, LEAK = ROOT / "results" / "tuned", ROOT / "results" / "app", ROOT / "results" / "leaky"
sys.path.insert(0, str(ROOT / "src"))
st.set_page_config(page_title="CACS-Stack results", layout="wide")
BASE = ["lightgbm", "random_forest", "logistic_regression", "isolation_forest"]
NAMES = [f"p_{n}" for n in BASE] + [f"c_{n}" for n in BASE] + ["prob_std", "log_amount"]
FILES = {"ULB": RES / "ulb_all_methods_clean.csv", "IEEE-CIS": RES / "ieee_all_methods.csv"}
PRE = {"ULB": "ulb", "IEEE-CIS": "ieee"}
PRED = {"ULB": RES / "predictions", "IEEE-CIS": RES / "predictions_ieee"}

@st.cache_data
def rd(p): return pd.read_csv(p)
def need(p):
    if not Path(p).exists():
        st.error(f"Missing result file: {Path(p).name}"); st.stop()
    return rd(str(p))
def show(fig, name):
    pass
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight"); st.image(b.getvalue(), width=520)
    st.download_button("Download chart (PNG)", b.getvalue(), name, "image/png", key=name); plt.close(fig)
def csv_btn(df, name):
    st.download_button("Download table (CSV)", df.to_csv(index=False).encode(), name, "text/csv", key="csv_" + name)

page = st.sidebar.radio("Module", ["1 Dataset Exploration", "2 Model Evaluation", "3 Cost Analysis",
                                   "4 Comparison and Statistics", "5 Literature Comparison", "6 Transaction Scoring"])
ds = st.sidebar.selectbox("Dataset", ["ULB", "IEEE-CIS"])
pre = PRE[ds]
st.title("CACS-Stack: competence-aware cost-sensitive stacking")
if ds == "IEEE-CIS":
    st.info("IEEE-CIS results use ONE seed (11) and 4 rounds: supplementary evidence, not a three-seed experiment.")

if page.startswith("1"):
    s = need(APP / f"{pre}_summary.csv").iloc[0]
    c = st.columns(4)
    c[0].metric("Records (after cleaning)", f"{int(s.rows_after_cleaning):,}"); c[1].metric("Frauds", f"{int(s.frauds):,}")
    c[2].metric("Fraud rate", f"{s.fraud_rate_pct:.3f}%"); c[3].metric("Exact duplicates removed", f"{int(s.exact_duplicates_removed):,}")
    st.write(f"Missing cells: {int(s.missing_cells):,}. Time span: {s.time_span_days:.1f} days."); st.write(f"Exact duplicate rows found in the raw file: {int(s.exact_duplicates_found):,}") if "exact_duplicates_found" in s.index else None
    ts = need(APP / f"{pre}_time_series.csv")
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(ts.period, ts.transactions); ax[0].set_ylabel("transactions")
    ax[1].plot(ts.period, ts.frauds, color="crimson"); ax[1].set_ylabel("frauds")
    ax[1].set_xlabel("hour since start" if ds == "ULB" else "day since start")
    show(fig, f"{pre}_time_series.png")
    ms = need(APP / f"{pre}_missing.csv"); st.subheader("Missing values per column (top 40)")
    st.dataframe(ms.sort_values("missing_pct", ascending=False).head(40)); csv_btn(ms, f"{pre}_missing.csv")

elif page.startswith("2"):
    d = need(FILES[ds])
    if ds == "ULB" and (RES / "ulb_bt_stack_corrected.csv").exists(): d = pd.concat([d, rd(str(RES / "ulb_bt_stack_corrected.csv"))], ignore_index=True)
    a, b, c = st.columns(3)
    rnd = a.selectbox("Round", sorted(d["round"].unique())); sd = b.selectbox("Seed", sorted(d.seed.unique()))
    m = c.selectbox("Method", sorted(d.method.unique()), index=sorted(d.method.unique()).index("V0_CACS_Stack"))
    r = d[(d["round"] == rnd) & (d.seed == sd) & (d.method == m)]
    if r.empty: st.warning("No result for this selection."); st.stop()
    r = r.iloc[0]
    cols = st.columns(6)
    for col, k in zip(cols, ["auprc", "roc_auc", "precision", "recall", "f1", "mcc"]): col.metric(k.upper(), f"{r[k]:.4f}")
    csv_btn(pd.DataFrame([r]), f"{pre}_metrics_{m}_r{rnd}_s{sd}.csv")
    l, rt = st.columns(2)
    with l:
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]]).astype(int)
        fig, ax = plt.subplots(figsize=(3.8, 3.4)); ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2): ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"]); ax.set_title(f"Confusion matrix (Ca={r.Ca})")
        show(fig, f"{pre}_cm_{m}_r{rnd}_s{sd}.png")
    with rt:
        f = PRED[ds] / f"preds_round{rnd}_seed{sd}.npz"
        if f.exists() and f"{m}__prob" in np.load(f).files:
            z = np.load(f); pr, rc, _ = precision_recall_curve(z["y"], z[f"{m}__prob"])
            fig, ax = plt.subplots(figsize=(4.2, 3.4)); ax.plot(rc, pr); ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Precision-recall curve")
            show(fig, f"{pre}_pr_{m}_r{rnd}_s{sd}.png")
        else: st.info("No stored test-window predictions for this method, so the precision-recall curve cannot be drawn. ULB: predictions were stored for V0-V4, S-Stack, CS-Stack and LightGBM alone (cost rule) only. IEEE-CIS: stored for all eight methods that were run.")
    st.subheader("Time")
    if ds == "IEEE-CIS" and "train_seconds_v0" in d: st.write(f"V0 training time this round (base learners, calibration, competence, meta-learner): {r.train_seconds_v0:.0f} s")
    else: st.write("V0 training time this round (refit for timing, seed 11, one CPU thread): " + (f"{rd(str(RES / 'ulb_training_time_seed11.csv')).set_index('round').seconds.get(int(rnd), float('nan')):.0f} s" if (RES / "ulb_training_time_seed11.csv").exists() else "not measured"))
    tm = RES / f"{pre}_timing_prediction_last_window.csv"
    if tm.exists(): st.write("V0 prediction time (median of 10 runs, one CPU thread, last window):"); st.dataframe(rd(str(tm)))

elif page.startswith("3"):
    cs = need(APP / "cost_sensitivity_all_methods.csv"); cs = cs[cs.dataset == ds]
    st.caption("Models were NOT retrained for other Ca values: only the alert rule changes (F1-threshold methods keep their threshold). Not shown for lack of stored predictions: ULB: V5, V6, LightGBM alone (F1 threshold), BT-Stack. IEEE-CIS: V4, V5, V6 and BT-Stack were not run.")
    ca = st.select_slider("Ca", options=[1, 2.5, 5, 10, 20], value=5)
    t = cs[cs.Ca == ca].groupby("method")[["total_cost", "savings"]].mean().sort_values("savings", ascending=False).reset_index()
    st.dataframe(t); csv_btn(t, f"{pre}_cost_ca{ca}.csv")
    pv = cs.groupby(["Ca", "method"]).savings.mean().unstack("method")
    fig, ax = plt.subplots(figsize=(8, 4.5)); pv.plot(ax=ax, marker="o"); ax.set_ylabel("mean savings"); ax.legend(fontsize=7, ncol=2)
    show(fig, f"{pre}_savings_vs_ca.png")

elif page.startswith("4"):
    d = need(FILES[ds]); g = d.groupby("method")[["auprc", "savings"]].mean().sort_values("auprc")
    fig, ax = plt.subplots(2, 1, figsize=(7, 7)); g.auprc.plot.barh(ax=ax[0], title="Mean AUPRC"); g.savings.plot.barh(ax=ax[1], title="Mean savings (Ca=5)"); ax[0].set_ylabel(""); ax[1].set_ylabel(""); fig.tight_layout()
    show(fig, f"{pre}_comparison.png")
    st.subheader("Paired bootstrap, method minus V0 (1,000 resamples, seed 0)")
    bt = need(RES / ("ulb_bootstrap_pooled_final.csv" if ds == "ULB" else "ieee_bootstrap_pooled.csv")); st.dataframe(bt); csv_btn(bt, f"{pre}_bootstrap.csv")
    st.subheader("Wilcoxon signed-rank with Holm correction")
    wu = need(RES / "ulb_wilcoxon_holm_final.csv"); st.write("ULB only: 6 round pairs (seeds averaged). The smallest possible p-value is 0.03125."); st.dataframe(wu); csv_btn(wu, "wilcoxon_ulb_6pairs.csv"); w = need(RES / "combined_wilcoxon_holm_10pairs.csv"); st.write("Combined: 6 ULB rounds (seed-averaged) + 4 IEEE-CIS rounds = 10 pairs"); st.dataframe(w); csv_btn(w, "wilcoxon_10pairs.csv")
    st.caption("Rounds within a dataset are not fully independent.")
    sh = need(RES / f"{pre}_shap_meta_importance_last_window.csv").sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(sh.feature, sh.mean_abs_shap); ax.set_title("Mean |SHAP| (V0, last window, seed 11)")
    show(fig, f"{pre}_shap.png")

elif page.startswith("5"):
    lit = pd.DataFrame([("Stacking hybrid", 98.73, 79.59, 88.14, 89.80), ("CatBoost", 97.44, 77.55, 86.36, 98.37), ("Random Forest", 97.40, 76.53, 85.71, 97.25),
        ("Decision Tree", 89.89, 81.63, 85.56, 90.80), ("XGBoost", 95.00, 77.55, 85.39, 97.83), ("Voting", 97.37, 75.51, 85.06, 97.45),
        ("Bagging", 97.30, 73.47, 83.72, 86.73), ("Random subspace", 95.95, 72.45, 82.56, 86.22), ("SVM", 97.02, 66.33, 78.79, 95.13),
        ("Logistic Regression", 88.06, 60.20, 71.52, 97.01)], columns=["Method", "Precision (%)", "Recall (%)", "F1 (%)", "AUC (%)"])
    st.subheader("Reported by Marazqah Btoush et al. (2025), Table 2, ULB, random split"); st.dataframe(lit); csv_btn(lit, "reference_table2.csv")
    u = need(RES / "ulb_all_methods_clean.csv"); bt = need(RES / "ulb_bt_stack_corrected.csv")
    ours = pd.concat([u[u.method.isin(["V0_CACS_Stack", "CS_Stack", "S_Stack", "LightGBM_Alone_Cost_Rule"])], bt])
    o = ours.groupby("method")[["precision", "recall", "f1", "roc_auc"]].mean().mul(100).round(2).reset_index()
    st.subheader("This study, ULB, time-ordered evaluation (mean of rounds; BT-Stack corrected is seed 11 only)"); st.dataframe(o); csv_btn(o, "this_study_vs_reference.csv")
    st.warning("Protocols differ (random split vs time-ordered rolling origin; different alert rules). Numbers are not directly comparable.")
    st.error("LEAKY demonstration: follows the printed code listing (meta-model fitted on test labels). NOT a valid performance estimate. It is shown to illustrate the size of the effect only.")
    lk = need(LEAK / "ulb_bt_stack_leakage_demo_LEAKY.csv")
    st.dataframe(lk.groupby("method")[["auprc", "precision", "recall", "f1", "savings"]].mean().round(4))

else:
    import joblib
    st.warning("Scoring demo only. Uses the model from the last Test 1 round (seed 11). Never used to report performance. First 5,000 rows are scored.")
    up_f = st.file_uploader("CSV with the dataset's feature columns", type="csv")
    ca = st.select_slider("Ca", options=[1, 2.5, 5, 10, 20], value=5)
    if up_f is not None:
        up = pd.read_csv(up_f).head(5000)
        s = joblib.load(ROOT / "models" / "tuned" / ("cacs_ulb_round5_seed11.joblib" if ds == "ULB" else "cacs_ieee_round3_seed11.joblib"))
        if ds == "ULB":
            vc = [c for c in s["feature_columns"] if c.startswith("V")]; miss = [c for c in ["Time", "Amount"] + vc if c not in up.columns]
            if miss: st.error(f"Missing columns: {miss}"); st.stop()
            X = up[vc].copy(); X["hour"] = np.floor(up.Time.astype(float) / 3600) % 24; X["log_amount"] = np.log1p(up.Amount.clip(lower=0))
            Rm = s["scaler"].transform(s["imputer"].transform(X[s["feature_columns"]].replace([np.inf, -np.inf], np.nan)))
            Xd = {k: Rm for k in BASE}; amount = up.Amount.to_numpy(float)
        else:
            miss = [c for c in ["TransactionDT", "TransactionAmt"] if c not in up.columns]
            if miss: st.error(f"Missing columns: {miss}"); st.stop()
            cat = list(s["encoder"].feature_names_in_); num = [c for c in s["names"] if c not in cat]
            up["hour"] = (up.TransactionDT // 3600) % 24; up["dow"] = (up.TransactionDT // 86400) % 7
            absent = [c for c in num + cat if c not in up.columns]
            if absent: st.info(f"{len(absent)} feature columns absent: treated as missing values.")
            for c in absent: up[c] = np.nan
            full = np.hstack([up[num].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32), s["encoder"].transform(up[cat].astype(object)).astype(np.float32)])
            Rm = s["scaler"].transform(s["imputer"].transform(full[:, s["top"]]))
            Xd = {k: (full if k == "lightgbm" else Rm) for k in BASE}; amount = up.TransactionAmt.to_numpy(float)
        from models import raw_score, calibrated_probability, make_meta_features
        import shap
        pr = {k: calibrated_probability(s["base_calibrators"][k], raw_score(m, Xd[k], k)) for k, m in s["base_models"].items()}
        f = make_meta_features(Rm, pr, s["pca"], s["neighbors"], s["yref"], s["pref"], amount)
        q = np.clip(s["meta"].predict_proba(f)[:, 1], 1e-6, 1 - 1e-6)
        p = calibrated_probability(s["meta_calibrator"], np.log(q / (1 - q)))
        sv = shap.TreeExplainer(s["meta"]).shap_values(f); sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3: sv = sv[:, :, 1]
        out = pd.DataFrame({"amount": amount, "fraud_probability": p, "alert": (p * amount > ca).astype(int),
                            "top_meta_feature": [NAMES[i] for i in np.abs(sv).argmax(1)]})
        st.dataframe(out); csv_btn(out, f"{pre}_scored.csv")



