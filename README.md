# CACS-Stack

Competence-Aware Cost-Sensitive Stacking for Credit Card Fraud Detection under Time-Ordered Evaluation.

Base learners: LightGBM, Random Forest, Logistic Regression, Isolation Forest. Meta-learner: LightGBM on 10 meta-features
(4 calibrated probabilities, 4 local-competence values, probability standard deviation, log(1+amount)).
Alert rule: probability x amount > Ca (primary Ca = 5).

## Setup
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
Place `creditcard.csv` in `data/raw/` and the IEEE-CIS `train_transaction.csv` / `train_identity.csv` in `data/raw/ieee_cis/`.

## Reproduce (run in this order)
    python src/tune_ulb.py                      # ULB tuning (round 0, seed 11)
    python src/run_cacs.py --seed S --round R   # ULB full model, S in {11,22,33}, R in 0..5
    python src/run_baselines_ablations_ulb.py   # S-Stack, CS-Stack, V0-V4
    python src/run_v5_v6_ulb.py                 # V5, V6
    python src/run_lgb_fair_ulb.py              # LightGBM alone (no is_unbalance)
    python src/run_bt_stack_ulb.py 11           # BT-Stack corrected + separate LEAKY demo
    python src/run_bootstrap_ulb.py             # saves test-window predictions
    python src/final_stats_ulb.py               # bootstrap + Wilcoxon/Holm (ULB)
    python src/run_ieee.py tune ; python src/run_ieee.py run 0 1 2 3
    python src/final_stats_ieee.py              # IEEE bootstrap, Ca sensitivity, 10-pair Wilcoxon/Holm
    python src/shap_timing_last_window.py ; python src/time_training_ulb.py
    python src/build_app_tables.py
    streamlit run app/streamlit_app.py
    python -m pytest tests -v

## Headline results (Ca = 5; every number is in `results/tuned/`)
| | ULB (3 seeds x 6 rounds) | IEEE-CIS (seed 11 x 4 rounds) |
|---|---|---|
| V0 AUPRC / savings | 0.681 / 0.559 | 0.448 / 0.687 |
| S-Stack AUPRC | 0.766 | 0.503 |
| CS-Stack AUPRC / savings | 0.766 / 0.548 | 0.485 / 0.687 |
| LightGBM alone (cost rule) AUPRC / savings | 0.214 / 0.488 | 0.549 / 0.704 |

Across the 10 dataset/round pairs, S-Stack and CS-Stack had higher AUPRC than V0 in all 10 (Holm p = 0.012).
No significant cost-savings advantage of V0 was found. The proposed method did not outperform simpler stacks on ranking.

## Limitations
- IEEE-CIS: one seed, four rounds; V4-V6 and BT-Stack not run there.
- Rounds within a dataset are not independent; seeds are averaged before testing.
- LightGBM base learner used `is_unbalance=True` (outside the approved grid); LightGBM was unstable on ULB.
- Ca sensitivity changes only the alert rule; models were not retrained.
- The printed-listing demonstration of Marazqah Btoush et al. (2025) is labelled LEAKY and is not a method or a performance claim.
  The printed listing differs from the train/test split described in their Algorithm 1.

Reference: Marazqah Btoush et al. (2025), PeerJ Computer Science 11, e3007, DOI 10.7717/peerj-cs.3007.
