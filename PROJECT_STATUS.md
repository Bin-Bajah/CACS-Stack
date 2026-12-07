# Build status against the supplied methodology

## Implemented in this starter
- ULB data loader, duplicate removal, time ordering and required ULB features.
- Rolling-origin split helper and automated split tests.
- Four specified base learners.
- Part-A preprocessing, Part-B Platt calibration and competence reference.
- 16-component PCA where feature dimensionality permits; 50-neighbour local competence (or all available reference rows if fewer than 50).
- Ten meta-features, cost-weighted LightGBM meta-learner, Part-C2 calibration.
- Cost-based alert rule and core detection/cost metrics.
- Basic Streamlit scoring prototype and model persistence.

## Not yet implemented / must not be claimed complete
- Hyperparameter search over all settings listed in the methodology.
- IEEE-CIS join, feature filtering, encoding, feature selection and 4-round evaluation.
- All three seeds and all six ULB rounds (run each explicitly).
- Ablations V1–V6.
- LightGBM-alone, S-Stack, CS-Stack comparisons.
- Btoush et al. (2025) corrected replication with both `predict` and `auto` stack methods.
- Separate leakage demonstration matching the paper's printed listing.
- Bootstrap confidence intervals, Wilcoxon–Holm tests, SHAP summary, latency benchmarks.
- Complete charts, one-page findings summary, experiment settings record, Chapter Three and Chapter Four.

The supplied methodology states that all reported metrics must come from actual program runs and that quick runs must never be reported. Do not invent missing outputs.
