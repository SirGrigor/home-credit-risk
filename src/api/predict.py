"""Prediction logic — load models, engineer features, predict, explain."""
import numpy as np
import joblib
import json
import shap
from pathlib import Path
from .schemas import ApplicationInput, PredictionResult, FactorExplanation, Decision, RiskTier

MODEL_DIR = Path(__file__).parent.parent.parent / "models"


class CreditRiskPredictor:
    """Loads models and provides predictions with explanations."""

    def __init__(self):
        self.models = None
        self.calibrator = None
        self.threshold_config = None
        self.metadata = None
        self.explainer = None

    def load(self):
        """Load all model artifacts."""
        self.models = [joblib.load(MODEL_DIR / f"lgb_fold{i}.joblib") for i in range(5)]

        calibrator_path = MODEL_DIR / "calibrator.joblib"
        if calibrator_path.exists():
            self.calibrator = joblib.load(calibrator_path)

        with open(MODEL_DIR / "model_metadata.json") as f:
            self.metadata = json.load(f)

        threshold_path = MODEL_DIR / "threshold_config.json"
        if threshold_path.exists():
            with open(threshold_path) as f:
                self.threshold_config = json.load(f)
        else:
            self.threshold_config = {
                "auto_approve_below": 0.05,
                "auto_reject_above": 0.07,
            }

        self.explainer = shap.TreeExplainer(self.models[0])

    def _build_features(self, app: ApplicationInput) -> np.ndarray:
        """Convert application input to feature vector matching training schema."""
        feature_names = self.metadata["feature_names"]
        features = {}

        # Direct mappings
        features["AMT_INCOME_TOTAL"] = app.amt_income_total
        features["AMT_CREDIT"] = app.amt_credit
        features["AMT_ANNUITY"] = app.amt_annuity
        features["AMT_GOODS_PRICE"] = app.amt_goods_price
        features["EXT_SOURCE_1"] = app.ext_source_1
        features["EXT_SOURCE_2"] = app.ext_source_2
        features["EXT_SOURCE_3"] = app.ext_source_3
        features["DAYS_BIRTH"] = app.days_birth
        features["DAYS_EMPLOYED"] = app.days_employed
        features["CNT_CHILDREN"] = app.cnt_children

        # DAYS_EMPLOYED anomaly flag
        features["DAYS_EMPLOYED_ANOMALY"] = 1 if app.days_employed is None else 0
        if app.days_employed is None:
            features["DAYS_EMPLOYED"] = np.nan

        # Domain features
        features["CREDIT_INCOME_RATIO"] = app.amt_credit / app.amt_income_total
        features["ANNUITY_INCOME_RATIO"] = (
            (app.amt_annuity / app.amt_income_total) if app.amt_annuity else np.nan
        )
        features["CREDIT_TERM"] = (
            (app.amt_credit / app.amt_annuity) if app.amt_annuity else np.nan
        )
        features["CREDIT_GOODS_RATIO"] = (
            (app.amt_credit / app.amt_goods_price) if app.amt_goods_price else np.nan
        )
        features["INCOME_PER_PERSON"] = app.amt_income_total / (app.cnt_children + 1)
        features["AGE_YEARS"] = -app.days_birth / 365.25
        features["EMPLOYED_YEARS"] = (
            (-app.days_employed / 365.25) if app.days_employed else np.nan
        )
        features["EMPLOYED_TO_AGE_RATIO"] = (
            (features["EMPLOYED_YEARS"] / features["AGE_YEARS"])
            if features["EMPLOYED_YEARS"] is not None and not np.isnan(features["EMPLOYED_YEARS"])
            else np.nan
        )

        # EXT_SOURCE combinations
        ext_values = [v for v in [app.ext_source_1, app.ext_source_2, app.ext_source_3] if v is not None]
        features["EXT_SOURCE_MEAN"] = np.mean(ext_values) if ext_values else np.nan
        features["EXT_SOURCE_STD"] = np.std(ext_values) if len(ext_values) > 1 else np.nan
        features["EXT_SOURCE_PROD"] = (
            (app.ext_source_1 if app.ext_source_1 is not None else 1)
            * (app.ext_source_2 if app.ext_source_2 is not None else 1)
            * (app.ext_source_3 if app.ext_source_3 is not None else 1)
            if ext_values else np.nan
        )
        features["EXT_SOURCE_1x2"] = (
            (app.ext_source_1 * app.ext_source_2)
            if app.ext_source_1 and app.ext_source_2 else np.nan
        )
        features["EXT_SOURCE_2x3"] = (
            (app.ext_source_2 * app.ext_source_3)
            if app.ext_source_2 and app.ext_source_3 else np.nan
        )
        features["EXT_SOURCE_1x3"] = (
            (app.ext_source_1 * app.ext_source_3)
            if app.ext_source_1 and app.ext_source_3 else np.nan
        )

        # Bureau features
        features["BUREAU_COUNT"] = app.bureau_loan_count
        features["BUREAU_ACTIVE_COUNT"] = app.bureau_active_count
        features["BUREAU_OVERDUE_COUNT"] = app.bureau_overdue_count
        if app.bureau_loan_count and app.bureau_active_count is not None:
            features["BUREAU_ACTIVE_RATIO"] = (
                app.bureau_active_count / max(app.bureau_loan_count, 1)
            )
        else:
            features["BUREAU_ACTIVE_RATIO"] = np.nan

        # Installment features
        features["INST_LATE_RATIO"] = app.inst_late_ratio
        features["INST_DAYS_LATE_MEAN"] = app.inst_days_late_mean

        # Build feature vector in the correct order
        vector = []
        for name in feature_names:
            vector.append(features.get(name, np.nan))

        return np.array(vector, dtype=np.float64).reshape(1, -1)

    def predict(self, app: ApplicationInput) -> PredictionResult:
        """Make a prediction with explanation."""
        features = self._build_features(app)

        # Average predictions across folds
        probabilities = [m.predict_proba(features)[:, 1][0] for m in self.models]
        raw_prob = float(np.mean(probabilities))

        # Calibrate if calibrator is available
        if self.calibrator:
            prob = float(self.calibrator.predict_proba([[raw_prob]])[:, 1][0])
        else:
            prob = raw_prob

        # Decision
        approve_below = self.threshold_config["auto_approve_below"]
        reject_above = self.threshold_config["auto_reject_above"]

        if prob < approve_below:
            decision = Decision.AUTO_APPROVE
            risk_tier = RiskTier.LOW
        elif prob >= reject_above:
            decision = Decision.AUTO_REJECT
            risk_tier = RiskTier.HIGH
        else:
            decision = Decision.MANUAL_REVIEW
            risk_tier = RiskTier.MEDIUM

        # SHAP explanation
        shap_values = self.explainer.shap_values(features)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        feature_names = self.metadata["feature_names"]
        shap_flat = shap_values[0]

        # Top 10 factors by absolute impact
        top_indices = np.argsort(np.abs(shap_flat))[::-1][:10]
        top_factors = []
        for idx in top_indices:
            impact = float(shap_flat[idx])
            if abs(impact) < 0.001:
                continue
            top_factors.append(FactorExplanation(
                feature=feature_names[idx],
                impact=round(impact, 4),
                direction="increases risk" if impact > 0 else "reduces risk",
                value=float(features[0][idx]) if not np.isnan(features[0][idx]) else None,
            ))

        return PredictionResult(
            probability=round(prob, 4),
            decision=decision,
            risk_tier=risk_tier,
            top_factors=top_factors,
        )


# Singleton
predictor = CreditRiskPredictor()
