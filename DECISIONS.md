# Decisions

Every significant technical decision documented with context, options considered, and reasoning.

---

### Model Selection: LightGBM
**Date:** 2026-03-26
**Context:** Needed to select a gradient boosting framework for production deployment.
**Options:**
1. LightGBM — AUC 0.788, 132s training
2. XGBoost — AUC 0.786, 1560s training
3. CatBoost — AUC 0.791, 270s training
**Decision:** LightGBM. CatBoost had marginally better AUC (+0.003) but LightGBM is 2x faster, has better ecosystem support, and the AUC difference is within noise. For production, speed of retraining and inference matters.
**Outcome:** LightGBM deployed. 5-fold CV, early stopping at ~500-700 trees.

---

### Feature Engineering Strategy: Multi-table Aggregation
**Date:** 2026-03-26
**Context:** 7 relational tables needed to be compressed into one row per applicant.
**Options:**
1. Use only application table features — simple but loses history signal
2. Basic aggregations (mean/max) on secondary tables
3. Domain-specific aggregations + time-weighted recent behavior
**Decision:** Option 3. Bureau: active/closed ratios, debt-to-credit ratio. Installments: late payment ratio, recent behavior window. Two-level aggregation for bureau_balance.
**Outcome:** +0.07 AUC over EXT_SOURCE-only baseline, proving secondary table features capture meaningful signal.

---

### Evaluation Metric: AUC-ROC over Accuracy
**Date:** 2026-03-26
**Context:** Dataset has 8% default rate — accuracy is misleading.
**Decision:** Primary metric AUC-ROC (threshold-independent ranking quality). Secondary: AUC-PR (better for imbalanced data). Never report accuracy.
**Outcome:** AUC-ROC = 0.788, AUC-PR = 0.281.

---

### Threshold Strategy: Business Cost Optimization
**Date:** 2026-03-26
**Context:** Model outputs probabilities, business needs decisions.
**Options:**
1. Default 0.5 threshold — standard but wrong for imbalanced data
2. Best F1 threshold (0.12) — balances precision/recall equally
3. Business cost threshold (0.07) — minimizes total cost (default cost 10x > rejection cost)
**Decision:** Three-tier system: auto-approve (<0.05), manual review (0.05-0.07), auto-reject (>0.07). Based on cost assumptions: default costs 500k, rejected good customer costs 50k.
**Outcome:** 51% auto-approved (2.4% default rate), 22% manual review, 26% auto-rejected. Reduces manual workload by 77%.

---

### Calibration: Platt Scaling Not Needed
**Date:** 2026-03-26
**Context:** Tree models are often poorly calibrated.
**Decision:** Tested Platt scaling. LightGBM was already well-calibrated (Brier 0.0659 raw vs 0.0671 calibrated — scaling made it slightly worse). Shipped raw probabilities.
**Outcome:** Calibrator saved as optional artifact but not applied in production by default.

---

### Docker: Slim Dependencies
**Date:** 2026-03-26
**Context:** Full dev environment is 1.4GB+ (includes XGBoost, CatBoost, Jupyter, matplotlib).
**Decision:** Separate `requirements.api.txt` with only API deps. Cut XGBoost (238MB), CatBoost (281MB), matplotlib (26MB), Jupyter (21MB).
**Outcome:** Docker image 849MB — 40% smaller than full stack.

---

### Feature Filtering: Three-Pass Approach
**Date:** 2026-03-26
**Context:** 122 raw features + hundreds of engineered features — need to identify noise.
**Options:**
1. Drop all columns with >50% missing
2. Drop based on correlation only
3. Three-pass: statistical filtering → correlation check → model-based importance
**Decision:** Option 3. Pass 1: drop >95% missing and near-zero variance. Pass 2: check correlation with target and missingness-as-feature. Pass 3: LightGBM feature importance after training.
**Outcome:** Kept missingness flags where NULL pattern predicts default. DAYS_EMPLOYED sentinel (365243) replaced with NaN + flag.
