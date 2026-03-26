"""API endpoint tests."""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(scope="module", autouse=True)
def _load_models():
    """Ensure models are loaded before tests."""
    from src.api.predict import predictor
    if predictor.models is None:
        predictor.load()


class TestHealth:
    def test_health_returns_ok(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model"] == "LightGBM"
        assert data["auc_roc"] > 0.7

    def test_health_has_feature_count(self):
        resp = client.get("/health")
        assert resp.json()["n_features"] > 100


class TestSampleData:
    def test_get_all_samples(self):
        resp = client.get("/sample-data")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 20

    def test_get_sample_by_id(self):
        resp = client.get("/sample-data/low-1")
        assert resp.status_code == 200
        assert resp.json()["id"] == "low-1"

    def test_get_nonexistent_sample(self):
        resp = client.get("/sample-data/nonexistent")
        assert resp.status_code == 404

    def test_get_samples_by_category(self):
        resp = client.get("/sample-data/category/low")
        assert resp.status_code == 200
        assert len(resp.json()) == 5

    def test_get_invalid_category(self):
        resp = client.get("/sample-data/category/invalid")
        assert resp.status_code == 404


class TestPredict:
    VALID_APPLICATION = {
        "amt_income_total": 200000,
        "amt_credit": 500000,
        "amt_annuity": 25000,
        "amt_goods_price": 450000,
        "ext_source_1": 0.5,
        "ext_source_2": 0.6,
        "ext_source_3": 0.55,
        "days_birth": -12000,
        "days_employed": -3000,
        "cnt_children": 1,
        "code_gender": "M",
        "name_education_type": "Higher education",
        "name_family_status": "Married",
        "flag_own_car": "Y",
        "flag_own_realty": "Y",
    }

    def test_predict_returns_valid_response(self):
        resp = client.post("/predict", json=self.VALID_APPLICATION)
        assert resp.status_code == 200
        data = resp.json()
        assert 0 <= data["probability"] <= 1
        assert data["decision"] in ["AUTO-APPROVE", "MANUAL REVIEW", "AUTO-REJECT"]
        assert data["risk_tier"] in ["low", "medium", "high"]
        assert len(data["top_factors"]) > 0

    def test_predict_minimal_fields(self):
        minimal = {
            "amt_income_total": 100000,
            "amt_credit": 200000,
            "days_birth": -10000,
            "code_gender": "F",
        }
        resp = client.post("/predict", json=minimal)
        assert resp.status_code == 200

    def test_predict_factors_have_direction(self):
        resp = client.post("/predict", json=self.VALID_APPLICATION)
        factors = resp.json()["top_factors"]
        for f in factors:
            assert f["direction"] in ["increases risk", "reduces risk"]
            assert "feature" in f
            assert "impact" in f

    def test_predict_low_risk_applicant(self):
        low_risk = {
            **self.VALID_APPLICATION,
            "ext_source_1": 0.9, "ext_source_2": 0.85, "ext_source_3": 0.8,
            "amt_income_total": 500000, "amt_credit": 200000,
        }
        resp = client.post("/predict", json=low_risk)
        data = resp.json()
        assert data["probability"] < 0.15

    def test_predict_high_risk_applicant(self):
        high_risk = {
            **self.VALID_APPLICATION,
            "ext_source_1": 0.1, "ext_source_2": 0.1, "ext_source_3": 0.1,
            "amt_income_total": 50000, "amt_credit": 900000,
            "days_employed": -100,
        }
        resp = client.post("/predict", json=high_risk)
        data = resp.json()
        assert data["probability"] > 0.05


class TestPredictValidation:
    def test_negative_income_rejected(self):
        resp = client.post("/predict", json={
            "amt_income_total": -1000, "amt_credit": 100000,
            "days_birth": -10000, "code_gender": "M",
        })
        assert resp.status_code == 422

    def test_zero_credit_rejected(self):
        resp = client.post("/predict", json={
            "amt_income_total": 100000, "amt_credit": 0,
            "days_birth": -10000, "code_gender": "M",
        })
        assert resp.status_code == 422

    def test_invalid_gender_rejected(self):
        resp = client.post("/predict", json={
            "amt_income_total": 100000, "amt_credit": 200000,
            "days_birth": -10000, "code_gender": "X",
        })
        assert resp.status_code == 422

    def test_ext_source_out_of_range_rejected(self):
        resp = client.post("/predict", json={
            "amt_income_total": 100000, "amt_credit": 200000,
            "days_birth": -10000, "code_gender": "M",
            "ext_source_1": 1.5,
        })
        assert resp.status_code == 422

    def test_missing_required_fields_rejected(self):
        resp = client.post("/predict", json={"amt_income_total": 100000})
        assert resp.status_code == 422

    def test_too_young_rejected(self):
        resp = client.post("/predict", json={
            "amt_income_total": 100000, "amt_credit": 200000,
            "days_birth": -5000, "code_gender": "M",  # ~13 years old
        })
        assert resp.status_code == 422


class TestBatchPredict:
    APP = {
        "amt_income_total": 200000, "amt_credit": 500000,
        "amt_annuity": 25000, "days_birth": -12000,
        "code_gender": "M", "ext_source_2": 0.5,
    }

    def test_batch_returns_predictions(self):
        resp = client.post("/predict/batch", json={"applications": [self.APP, self.APP]})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["predictions"]) == 2
        assert data["summary"]["total"] == 2

    def test_batch_summary_counts(self):
        resp = client.post("/predict/batch", json={"applications": [self.APP] * 5})
        data = resp.json()
        s = data["summary"]
        assert s["auto_approve"] + s["manual_review"] + s["auto_reject"] == 5

    def test_batch_empty_rejected(self):
        resp = client.post("/predict/batch", json={"applications": []})
        assert resp.status_code == 422

    def test_batch_over_limit_rejected(self):
        resp = client.post("/predict/batch", json={"applications": [self.APP] * 101})
        assert resp.status_code == 422


class TestFrontend:
    def test_frontend_loads(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Home Credit Risk Predictor" in resp.text
