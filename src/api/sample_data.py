"""Embedded test dataset with variety of risk profiles."""

SAMPLE_APPLICATIONS = [
    # === LOW RISK (5) — should auto-approve ===
    {
        "id": "low-1",
        "label": "Stable professional, high scores",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 350000, "amt_credit": 500000, "amt_annuity": 25000,
            "amt_goods_price": 450000, "ext_source_1": 0.85, "ext_source_2": 0.78,
            "ext_source_3": 0.72, "days_birth": -14600, "days_employed": -5000,
            "cnt_children": 1, "code_gender": "F", "name_education_type": "Higher education",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 3, "bureau_active_count": 1, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.02, "inst_days_late_mean": -5.0,
        }
    },
    {
        "id": "low-2",
        "label": "Senior employee, no debt",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 500000, "amt_credit": 300000, "amt_annuity": 15000,
            "amt_goods_price": 280000, "ext_source_1": 0.90, "ext_source_2": 0.85,
            "ext_source_3": 0.80, "days_birth": -18000, "days_employed": -8000,
            "cnt_children": 2, "code_gender": "M", "name_education_type": "Higher education",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 5, "bureau_active_count": 0, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.0, "inst_days_late_mean": -10.0,
        }
    },
    {
        "id": "low-3",
        "label": "Young professional, good history",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 200000, "amt_credit": 200000, "amt_annuity": 12000,
            "amt_goods_price": 180000, "ext_source_1": 0.70, "ext_source_2": 0.72,
            "ext_source_3": 0.68, "days_birth": -10000, "days_employed": -2500,
            "cnt_children": 0, "code_gender": "F", "name_education_type": "Higher education",
            "name_family_status": "Single / not married", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 2, "bureau_active_count": 1, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.05, "inst_days_late_mean": -2.0,
        }
    },
    {
        "id": "low-4",
        "label": "Homeowner, small loan",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 180000, "amt_credit": 100000, "amt_annuity": 8000,
            "amt_goods_price": 95000, "ext_source_1": 0.65, "ext_source_2": 0.70,
            "ext_source_3": 0.75, "days_birth": -16000, "days_employed": -6000,
            "cnt_children": 3, "code_gender": "M", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 4, "bureau_active_count": 1, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.01, "inst_days_late_mean": -3.0,
        }
    },
    {
        "id": "low-5",
        "label": "Retired, pension income, clean record",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 150000, "amt_credit": 80000, "amt_annuity": 5000,
            "amt_goods_price": 75000, "ext_source_1": 0.60, "ext_source_2": 0.75,
            "ext_source_3": 0.70, "days_birth": -22000, "days_employed": None,
            "cnt_children": 0, "code_gender": "F", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Widow", "flag_own_car": "N", "flag_own_realty": "Y",
            "bureau_loan_count": 2, "bureau_active_count": 0, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.0, "inst_days_late_mean": None,
        }
    },

    # === HIGH RISK (5) — should auto-reject ===
    {
        "id": "high-1",
        "label": "Low scores, many overdue loans",
        "expected": "AUTO-REJECT",
        "data": {
            "amt_income_total": 90000, "amt_credit": 600000, "amt_annuity": 35000,
            "amt_goods_price": 550000, "ext_source_1": 0.10, "ext_source_2": 0.15,
            "ext_source_3": 0.12, "days_birth": -9000, "days_employed": -300,
            "cnt_children": 2, "code_gender": "M", "name_education_type": "Lower secondary",
            "name_family_status": "Single / not married", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 8, "bureau_active_count": 5, "bureau_overdue_count": 3,
            "inst_late_ratio": 0.45, "inst_days_late_mean": 25.0,
        }
    },
    {
        "id": "high-2",
        "label": "New employee, huge loan request",
        "expected": "AUTO-REJECT",
        "data": {
            "amt_income_total": 70000, "amt_credit": 900000, "amt_annuity": 45000,
            "amt_goods_price": 850000, "ext_source_1": 0.20, "ext_source_2": 0.18,
            "ext_source_3": None, "days_birth": -8500, "days_employed": -100,
            "cnt_children": 3, "code_gender": "M", "name_education_type": "Lower secondary",
            "name_family_status": "Civil marriage", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 6, "bureau_active_count": 4, "bureau_overdue_count": 2,
            "inst_late_ratio": 0.35, "inst_days_late_mean": 15.0,
        }
    },
    {
        "id": "high-3",
        "label": "History of late payments",
        "expected": "AUTO-REJECT",
        "data": {
            "amt_income_total": 120000, "amt_credit": 400000, "amt_annuity": 22000,
            "amt_goods_price": 380000, "ext_source_1": 0.25, "ext_source_2": 0.22,
            "ext_source_3": 0.20, "days_birth": -11000, "days_employed": -1500,
            "cnt_children": 1, "code_gender": "F", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Separated", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 7, "bureau_active_count": 3, "bureau_overdue_count": 2,
            "inst_late_ratio": 0.55, "inst_days_late_mean": 30.0,
        }
    },
    {
        "id": "high-4",
        "label": "Very young, no credit history, big loan",
        "expected": "AUTO-REJECT",
        "data": {
            "amt_income_total": 60000, "amt_credit": 500000, "amt_annuity": 30000,
            "amt_goods_price": 480000, "ext_source_1": None, "ext_source_2": 0.20,
            "ext_source_3": None, "days_birth": -7500, "days_employed": -200,
            "cnt_children": 0, "code_gender": "M", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Single / not married", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 0, "bureau_active_count": 0, "bureau_overdue_count": 0,
            "inst_late_ratio": None, "inst_days_late_mean": None,
        }
    },
    {
        "id": "high-5",
        "label": "Multiple active debts, low income",
        "expected": "AUTO-REJECT",
        "data": {
            "amt_income_total": 80000, "amt_credit": 350000, "amt_annuity": 20000,
            "amt_goods_price": 330000, "ext_source_1": 0.15, "ext_source_2": 0.25,
            "ext_source_3": 0.18, "days_birth": -12000, "days_employed": -800,
            "cnt_children": 4, "code_gender": "F", "name_education_type": "Lower secondary",
            "name_family_status": "Married", "flag_own_car": "N", "flag_own_realty": "N",
            "bureau_loan_count": 10, "bureau_active_count": 6, "bureau_overdue_count": 4,
            "inst_late_ratio": 0.40, "inst_days_late_mean": 20.0,
        }
    },

    # === BORDERLINE (5) — should go to manual review ===
    {
        "id": "mid-1",
        "label": "Average scores, moderate debt",
        "expected": "MANUAL REVIEW",
        "data": {
            "amt_income_total": 160000, "amt_credit": 350000, "amt_annuity": 18000,
            "amt_goods_price": 320000, "ext_source_1": 0.45, "ext_source_2": 0.50,
            "ext_source_3": 0.48, "days_birth": -13000, "days_employed": -3000,
            "cnt_children": 1, "code_gender": "M", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 4, "bureau_active_count": 2, "bureau_overdue_count": 1,
            "inst_late_ratio": 0.10, "inst_days_late_mean": 3.0,
        }
    },
    {
        "id": "mid-2",
        "label": "Good income but some late payments",
        "expected": "MANUAL REVIEW",
        "data": {
            "amt_income_total": 250000, "amt_credit": 450000, "amt_annuity": 22000,
            "amt_goods_price": 420000, "ext_source_1": 0.50, "ext_source_2": 0.45,
            "ext_source_3": 0.40, "days_birth": -14000, "days_employed": -4000,
            "cnt_children": 2, "code_gender": "F", "name_education_type": "Higher education",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 5, "bureau_active_count": 2, "bureau_overdue_count": 1,
            "inst_late_ratio": 0.15, "inst_days_late_mean": 5.0,
        }
    },
    {
        "id": "mid-3",
        "label": "Mixed signals — good job, no scores",
        "expected": "MANUAL REVIEW",
        "data": {
            "amt_income_total": 300000, "amt_credit": 400000, "amt_annuity": 20000,
            "amt_goods_price": 380000, "ext_source_1": None, "ext_source_2": 0.40,
            "ext_source_3": None, "days_birth": -11500, "days_employed": -3500,
            "cnt_children": 0, "code_gender": "M", "name_education_type": "Higher education",
            "name_family_status": "Single / not married", "flag_own_car": "Y", "flag_own_realty": "N",
            "bureau_loan_count": 2, "bureau_active_count": 1, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.08, "inst_days_late_mean": 1.0,
        }
    },
    {
        "id": "mid-4",
        "label": "Recovering — past overdue, now clean",
        "expected": "MANUAL REVIEW",
        "data": {
            "amt_income_total": 180000, "amt_credit": 250000, "amt_annuity": 14000,
            "amt_goods_price": 230000, "ext_source_1": 0.40, "ext_source_2": 0.48,
            "ext_source_3": 0.42, "days_birth": -15000, "days_employed": -5000,
            "cnt_children": 2, "code_gender": "F", "name_education_type": "Secondary / secondary special",
            "name_family_status": "Married", "flag_own_car": "N", "flag_own_realty": "Y",
            "bureau_loan_count": 6, "bureau_active_count": 1, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.20, "inst_days_late_mean": 8.0,
        }
    },
    {
        "id": "mid-5",
        "label": "Self-employed, irregular income pattern",
        "expected": "MANUAL REVIEW",
        "data": {
            "amt_income_total": 220000, "amt_credit": 300000, "amt_annuity": 16000,
            "amt_goods_price": 280000, "ext_source_1": 0.55, "ext_source_2": 0.42,
            "ext_source_3": 0.50, "days_birth": -12500, "days_employed": -1000,
            "cnt_children": 1, "code_gender": "M", "name_education_type": "Higher education",
            "name_family_status": "Civil marriage", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 3, "bureau_active_count": 2, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.12, "inst_days_late_mean": 4.0,
        }
    },

    # === EDGE CASES (5) — test validation and missing data handling ===
    {
        "id": "edge-1",
        "label": "Minimal data — only required fields",
        "expected": "UNKNOWN",
        "data": {
            "amt_income_total": 100000, "amt_credit": 200000,
            "days_birth": -10000, "code_gender": "M",
        }
    },
    {
        "id": "edge-2",
        "label": "Very high income, very small loan",
        "expected": "AUTO-APPROVE",
        "data": {
            "amt_income_total": 5000000, "amt_credit": 50000, "amt_annuity": 3000,
            "amt_goods_price": 45000, "ext_source_1": 0.95, "ext_source_2": 0.92,
            "ext_source_3": 0.88, "days_birth": -16000, "days_employed": -10000,
            "cnt_children": 0, "code_gender": "F", "name_education_type": "Higher education",
            "name_family_status": "Married", "flag_own_car": "Y", "flag_own_realty": "Y",
            "bureau_loan_count": 1, "bureau_active_count": 0, "bureau_overdue_count": 0,
            "inst_late_ratio": 0.0, "inst_days_late_mean": -15.0,
        }
    },
    {
        "id": "edge-3",
        "label": "Oldest possible applicant",
        "expected": "UNKNOWN",
        "data": {
            "amt_income_total": 100000, "amt_credit": 100000, "amt_annuity": 6000,
            "amt_goods_price": 95000, "ext_source_2": 0.65,
            "days_birth": -36000, "days_employed": -20000,
            "cnt_children": 0, "code_gender": "F", "name_education_type": "Higher education",
            "name_family_status": "Widow", "flag_own_car": "N", "flag_own_realty": "Y",
        }
    },
    {
        "id": "edge-4",
        "label": "Youngest possible applicant",
        "expected": "UNKNOWN",
        "data": {
            "amt_income_total": 50000, "amt_credit": 150000, "amt_annuity": 10000,
            "amt_goods_price": 140000, "ext_source_2": 0.30,
            "days_birth": -6600, "code_gender": "M",
            "name_education_type": "Secondary / secondary special",
            "name_family_status": "Single / not married",
        }
    },
    {
        "id": "edge-5",
        "label": "All optional fields missing",
        "expected": "UNKNOWN",
        "data": {
            "amt_income_total": 150000, "amt_credit": 300000,
            "days_birth": -12000, "code_gender": "F",
        }
    },
]


def get_all_samples():
    return SAMPLE_APPLICATIONS


def get_sample_by_id(sample_id: str):
    for s in SAMPLE_APPLICATIONS:
        if s["id"] == sample_id:
            return s
    return None


def get_samples_by_category(category: str):
    prefix = category.lower()
    return [s for s in SAMPLE_APPLICATIONS if s["id"].startswith(prefix)]
