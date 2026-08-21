"""
AI-Powered Personalized Drug Recommendation System
Pharmacogenomics + Clinical Data using CatBoost.
"""

import os
import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from catboost import CatBoostClassifier, CatBoostRegressor


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH = "data/final_v5_pharmgkb_dataset.csv"
MODEL_DIR = "models"
DROP_COLS = ["patient_id", "evidence_source"]
TARGET_CLASS = "recommendation"
TARGET_RISK = "toxicity_risk_score"
TARGET_EFF = "effectiveness_score"

INDICATION_DRUG_MAP = {
    "Pain": ["Codeine", "Tramadol"],
    "Cardiology": ["Clopidogrel", "Warfarin", "Simvastatin"],
    "Cancer": ["Fluorouracil", "Mercaptopurine"],
    "Psychiatry": ["Escitalopram", "Amitriptyline"],
}

# Typical adult starting doses (mg/day) — heuristic anchors only.
BASE_DOSE_MG = {
    "Codeine": 60,
    "Tramadol": 100,
    "Clopidogrel": 75,
    "Warfarin": 5,
    "Simvastatin": 20,
    "Fluorouracil": 500,
    "Mercaptopurine": 75,
    "Escitalopram": 10,
    "Amitriptyline": 50,
}

NONE_LABEL = "—"

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------
def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop)
    return df


def split_features_targets(df: pd.DataFrame):
    targets = [TARGET_CLASS, TARGET_RISK, TARGET_EFF]
    X = df.drop(columns=targets)
    y_class = df[TARGET_CLASS]
    y_risk = df[TARGET_RISK].astype(float)
    y_eff = df[TARGET_EFF].astype(float)
    return X, y_class, y_risk, y_eff


def detect_categorical(X: pd.DataFrame):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


def compute_defaults(df: pd.DataFrame) -> dict:
    """Median for numerics, mode/'Unknown' for categoricals."""
    X, _, _, _ = split_features_targets(df)
    cat_cols = detect_categorical(X)
    numeric_medians = {}
    for c in X.columns:
        if c not in cat_cols:
            numeric_medians[c] = float(pd.to_numeric(X[c], errors="coerce").median())
    categorical_modes = {}
    for c in cat_cols:
        s = X[c].dropna().astype(str)
        categorical_modes[c] = s.mode().iloc[0] if len(s) else "Unknown"
    return {
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "categorical_columns": cat_cols,
        "feature_columns": list(X.columns),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_models(df: pd.DataFrame):
    X, y_class, y_risk, y_eff = split_features_targets(df)
    X = X.copy()
    cat_cols = detect_categorical(X)

    for c in cat_cols:
        X[c] = X[c].fillna("Unknown").astype(str)
    for c in X.columns:
        if c not in cat_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).astype(float)

    X_train, X_test, yc_train, yc_test, yr_train, yr_test, ye_train, ye_test = (
        train_test_split(
            X, y_class, y_risk, y_eff, test_size=0.2, random_state=42, stratify=y_class
        )
    )

    common = dict(
        iterations=400,
        depth=6,
        learning_rate=0.08,
        cat_features=cat_cols,
        random_seed=42,
        verbose=False,
    )
    clf = CatBoostClassifier(loss_function="MultiClass", **common)
    clf.fit(X_train, yc_train)

    reg_risk = CatBoostRegressor(loss_function="RMSE", **common)
    reg_risk.fit(X_train, yr_train)

    reg_eff = CatBoostRegressor(loss_function="RMSE", **common)
    reg_eff.fit(X_train, ye_train)

    yc_pred = clf.predict(X_test).flatten()
    yr_pred = reg_risk.predict(X_test)
    ye_pred = reg_eff.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(yc_test, yc_pred),
        "f1": f1_score(yc_test, yc_pred, average="weighted"),
        "rmse_risk": math.sqrt(mean_squared_error(yr_test, yr_pred)),
        "rmse_eff": math.sqrt(mean_squared_error(ye_test, ye_pred)),
    }

    artifacts = {
        "clf": clf,
        "reg_risk": reg_risk,
        "reg_eff": reg_eff,
        "feature_columns": list(X.columns),
        "categorical_columns": cat_cols,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": yc_test,
    }
    joblib.dump(artifacts, os.path.join(MODEL_DIR, "drug_models.joblib"))
    return artifacts


def load_or_train(df: pd.DataFrame, retrain: bool = False):
    path = os.path.join(MODEL_DIR, "drug_models.joblib")
    if not retrain and os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass
    return train_models(df)


# ---------------------------------------------------------------------------
# Prediction (with missing-value handling)
# ---------------------------------------------------------------------------
def _is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() in ("", NONE_LABEL):
        return True
    return False


def preprocess_patient(patient_dict: dict, artifacts: dict) -> pd.DataFrame:
    cols = artifacts["feature_columns"]
    cat_cols = set(artifacts["categorical_columns"])
    medians = artifacts.get("numeric_medians", {})
    modes = artifacts.get("categorical_modes", {})

    row = {}
    for c in cols:
        v = patient_dict.get(c, None)
        if c in cat_cols:
            if _is_missing(v):
                row[c] = str(modes.get(c, "Unknown"))
            else:
                row[c] = str(v)
        else:
            if _is_missing(v):
                row[c] = float(medians.get(c, 0.0))
            else:
                try:
                    row[c] = float(v)
                except (TypeError, ValueError):
                    row[c] = float(medians.get(c, 0.0))
    return pd.DataFrame([row], columns=cols)


def predict_patient(patient_dict: dict, artifacts: dict) -> dict:
    X = preprocess_patient(patient_dict, artifacts)
    rec = artifacts["clf"].predict(X).flatten()[0]
    risk = float(np.clip(artifacts["reg_risk"].predict(X)[0], 0.0, 1.0))
    eff = float(np.clip(artifacts["reg_eff"].predict(X)[0], 0.0, 1.0))
    return {
        "Recommendation": str(rec),
        "Toxicity Risk": round(risk, 3),
        "Effectiveness": round(eff, 3),
    }


# ---------------------------------------------------------------------------
# Dosage estimation (heuristic, explainable)
# ---------------------------------------------------------------------------
def _safe_float(v, default):
    try:
        if _is_missing(v):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def estimate_dosage(patient: dict, drug: str, prediction: dict) -> dict:
    base = BASE_DOSE_MG.get(drug)
    risk = float(prediction.get("Toxicity Risk", 0.0))
    eff = float(prediction.get("Effectiveness", 0.0))
    age = _safe_float(patient.get("age"), 50)
    egfr = _safe_float(patient.get("egfr"), 90)

    factor = 1.0
    reasons = []
    if age > 65:
        factor *= 0.75
        reasons.append("age > 65")
    if egfr < 60:
        factor *= 0.75
        reasons.append("eGFR < 60")
    if risk > 0.6:
        factor *= 0.6
        reasons.append("toxicity risk > 0.6")
    if eff < 0.5 and risk < 0.3:
        factor *= 1.15
        reasons.append("low effectiveness with low toxicity")

    factor = max(0.25, min(factor, 1.3))

    if factor <= 0.7:
        category = "Low"
    elif factor >= 1.1:
        category = "High"
    else:
        category = "Standard"

    if base is not None:
        recommended_mg = round(base * factor, 1)
        dose_str = f"{recommended_mg} mg/day ({category})"
    else:
        recommended_mg = None
        dose_str = category

    if not reasons:
        explanation = "Standard dose — no adjustments triggered."
    else:
        verb = "Adjusted" if factor != 1.0 else "Reviewed"
        if factor < 1.0:
            verb = "Reduced"
        elif factor > 1.0:
            verb = "Increased"
        explanation = f"{verb} due to: " + ", ".join(reasons) + "."

    return {
        "category": category,
        "recommended_mg": recommended_mg,
        "factor": round(factor, 3),
        "display": dose_str,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# Alternative ranking
# ---------------------------------------------------------------------------
def suggest_alternatives(patient_dict: dict, artifacts: dict, top_n: int = 3):
    indication = patient_dict.get("indication")
    if _is_missing(indication):
        return []
    drugs = INDICATION_DRUG_MAP.get(str(indication), [])
    if not drugs:
        return []

    options = []
    for drug in drugs:
        candidate = dict(patient_dict)
        candidate["drug"] = drug
        pred = predict_patient(candidate, artifacts)
        score = 0.7 * pred["Effectiveness"] - 0.3 * pred["Toxicity Risk"]
        dose = estimate_dosage(candidate, drug, pred)
        options.append(
            {
                "drug": drug,
                "recommendation": pred["Recommendation"],
                "effectiveness": pred["Effectiveness"],
                "toxicity": pred["Toxicity Risk"],
                "score": round(score, 3),
                "dosage": dose["display"],
                "dosage_category": dose["category"],
                "dosage_mg": dose["recommended_mg"],
                "dosage_explanation": dose["explanation"],
            }
        )

    options.sort(key=lambda o: o["score"], reverse=True)
    return options[:top_n]


# ---------------------------------------------------------------------------
# Validation against benchmark pharmacogenomic cases
# ---------------------------------------------------------------------------
BENCHMARK_CASES = [
    {
        "name": "Codeine + CYP2D6 Poor → low effectiveness, alternative drug",
        "patient": {
            "age": 55,
            "sex": "Female",
            "ethnicity": "European",
            "drug": "Codeine",
            "indication": "Pain",
            "gene": "CYP2D6",
            "phenotype": "Poor",
            "egfr": 90,
            "alt_u_l": 25,
            "weight_kg": 70,
            "smoker": 0,
            "comorbidity": "None",
            "concurrent_meds_count": 2,
            "prior_failure": 0,
        },
        "expect": {"low_effectiveness": True, "alternative_or_contra": True},
    },
    {
        "name": "Clopidogrel + CYP2C19 Poor → low effectiveness",
        "patient": {
            "age": 60,
            "sex": "Male",
            "ethnicity": "East Asian",
            "drug": "Clopidogrel",
            "indication": "Cardiology",
            "gene": "CYP2C19",
            "phenotype": "Poor",
            "egfr": 88,
            "alt_u_l": 30,
            "weight_kg": 78,
            "smoker": 0,
            "comorbidity": "CAD",
            "concurrent_meds_count": 3,
            "prior_failure": 0,
        },
        "expect": {"low_effectiveness": True},
    },
    {
        "name": "Fluorouracil + DPYD Deficient → high toxicity risk",
        "patient": {
            "age": 50,
            "sex": "Male",
            "ethnicity": "European",
            "drug": "Fluorouracil",
            "indication": "Cancer",
            "gene": "DPYD",
            "phenotype": "Deficient",
            "egfr": 85,
            "alt_u_l": 35,
            "weight_kg": 72,
            "smoker": 0,
            "comorbidity": "None",
            "concurrent_meds_count": 1,
            "prior_failure": 0,
        },
        "expect": {"high_toxicity": True},
    },
]


def validate_models(artifacts: dict):
    results = []
    for case in BENCHMARK_CASES:
        pred = predict_patient(case["patient"], artifacts)
        eff = pred["Effectiveness"]
        risk = pred["Toxicity Risk"]
        rec = pred["Recommendation"]

        checks = []
        passed = True
        if case["expect"].get("low_effectiveness"):
            ok = eff < 0.4
            checks.append(("effectiveness < 0.4", ok, eff))
            passed = passed and ok
        if case["expect"].get("high_toxicity"):
            ok = risk > 0.7
            checks.append(("toxicity > 0.7", ok, risk))
            passed = passed and ok
        if case["expect"].get("alternative_or_contra"):
            ok = rec in ("Alternative Drug", "Contraindicated")
            checks.append(("recommendation is Alternative/Contraindicated", ok, rec))
            passed = passed and ok

        results.append(
            {
                "name": case["name"],
                "prediction": pred,
                "checks": checks,
                "passed": passed,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def risk_label(value: float) -> str:
    if value < 0.3:
        return "Low"
    if value < 0.6:
        return "Moderate"
    return "High"


# Color palette: green = good/safe, amber = caution, red = danger
COLOR_GREEN = "#1b873a"
COLOR_AMBER = "#c77700"
COLOR_RED = "#c0292b"
COLOR_NEUTRAL = "#555555"


def risk_color(value: float) -> str:
    if value < 0.3:
        return COLOR_GREEN
    if value < 0.6:
        return COLOR_AMBER
    return COLOR_RED


def effectiveness_label(value: float) -> str:
    if value < 0.4:
        return "Low"
    if value < 0.7:
        return "Moderate"
    return "High"


def effectiveness_color(value: float) -> str:
    if value < 0.4:
        return COLOR_RED
    if value < 0.7:
        return COLOR_AMBER
    return COLOR_GREEN


def recommendation_color(rec: str) -> str:
    r = (rec or "").lower()
    if "contraindicated" in r:
        return COLOR_RED
    if "alternative" in r or "reduce" in r:
        return COLOR_AMBER
    if "preferred" in r or "standard" in r:
        return COLOR_GREEN
    return COLOR_NEUTRAL


def colored_metric(label: str, value_text: str, color: str, sub: str = ""):
    sub_html = (
        f"<div style='font-size:0.85rem;color:{color};margin-top:2px;'>{sub}</div>"
        if sub
        else ""
    )
    st.markdown(
        f"""
        <div style="
            border-left:6px solid {color};
            background:{color}14;
            padding:10px 14px;
            border-radius:6px;
            margin-bottom:8px;">
            <div style="font-size:0.8rem;color:#444;text-transform:uppercase;
                        letter-spacing:0.04em;">{label}</div>
            <div style="font-size:1.5rem;font-weight:600;color:{color};">{value_text}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendation_badge(rec: str):
    color = recommendation_color(rec)
    st.markdown(
        f"""
        <div style="
            background:{color};
            color:white;
            padding:14px 18px;
            border-radius:8px;
            font-size:1.15rem;
            font-weight:600;
            margin-bottom:10px;">
            Recommendation: {rec}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=True)
def get_artifacts(retrain: bool = False):
    df = load_dataset()
    arts = load_or_train(df, retrain=retrain)
    defaults = compute_defaults(df)
    arts["numeric_medians"] = defaults["numeric_medians"]
    arts["categorical_modes"] = defaults["categorical_modes"]
    return df, arts


def _opt_num(label, **kwargs):
    """Number input that allows empty (returns None when blank)."""
    return st.number_input(label, value=None, placeholder="optional", **kwargs)


def _opt_select(label, options):
    return st.selectbox(label, [NONE_LABEL] + list(options))


def main():
    st.set_page_config(
        page_title="AI-Powered Personalized Drug Recommendation System",
        layout="wide",
    )
    st.title("AI-Powered Personalized Drug Recommendation System")
    st.caption("Pharmacogenomics + Clinical Data — CatBoost models")

    with st.spinner("Loading dataset and training models (first run only)…"):
        df, artifacts = get_artifacts()

    metrics = artifacts["metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (recommendation)", f"{metrics['accuracy']:.3f}")
    m2.metric("F1 (weighted)", f"{metrics['f1']:.3f}")
    m3.metric("RMSE — toxicity risk", f"{metrics['rmse_risk']:.3f}")
    m4.metric("RMSE — effectiveness", f"{metrics['rmse_eff']:.3f}")

    with st.sidebar:
        st.header("Models")
        if st.button("Retrain models"):
            get_artifacts.clear()
            with st.spinner("Retraining…"):
                df, artifacts = get_artifacts(retrain=True)
            st.success("Models retrained.")
        st.write(f"Dataset rows: **{len(df):,}**")
        st.write(f"Features: **{len(artifacts['feature_columns'])}**")
        st.divider()
        st.caption(
            "All fields below are optional. Missing numerics are filled with "
            "the dataset median; missing categoricals with the most common value."
        )

    def opts(col):
        return sorted(df[col].dropna().astype(str).unique().tolist())

    # --- Indication picked OUTSIDE the form so the drug dropdown can react ---
    st.subheader("Patient input")
    indication = st.selectbox(
        "Indication",
        [NONE_LABEL] + list(INDICATION_DRUG_MAP.keys()),
        help="Drives which drugs are available below.",
    )
    if indication != NONE_LABEL:
        drug_choices = INDICATION_DRUG_MAP.get(indication, [])
    else:
        drug_choices = sorted({d for ds in INDICATION_DRUG_MAP.values() for d in ds})

    with st.form("patient_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = _opt_num("Age", min_value=0, max_value=120, step=1)
            sex = _opt_select("Sex", opts("sex"))
            ethnicity = _opt_select("Ethnicity", opts("ethnicity"))
            drug = _opt_select("Drug", drug_choices)
        with c2:
            gene = _opt_select("Gene", opts("gene"))
            phenotype = _opt_select("Phenotype", opts("phenotype"))
            egfr = _opt_num("eGFR (mL/min/1.73m²)", min_value=0, max_value=250, step=1)
            alt_u_l = _opt_num("ALT (U/L)", min_value=0, max_value=500, step=1)
        with c3:
            weight_kg = _opt_num("Weight (kg)", min_value=0, max_value=400, step=1)
            smoker_lbl = st.selectbox("Smoker", [NONE_LABEL, "No", "Yes"])
            comorbidity = _opt_select("Comorbidity", opts("comorbidity"))
            concurrent_meds_count = _opt_num(
                "Concurrent medications count", min_value=0, max_value=30, step=1
            )
            prior_failure_lbl = st.selectbox(
                "Prior treatment failure", [NONE_LABEL, "No", "Yes"]
            )

        b1, b2 = st.columns(2)
        predict_clicked = b1.form_submit_button("Predict", use_container_width=True)
        suggest_clicked = b2.form_submit_button(
            "Suggest Best Drug and Dosage", use_container_width=True
        )

    def lbl_to_bin(v):
        if v == "Yes":
            return 1
        if v == "No":
            return 0
        return None

    patient = {
        "age": age,
        "sex": None if sex == NONE_LABEL else sex,
        "ethnicity": None if ethnicity == NONE_LABEL else ethnicity,
        "drug": None if drug == NONE_LABEL else drug,
        "indication": None if indication == NONE_LABEL else indication,
        "gene": None if gene == NONE_LABEL else gene,
        "phenotype": None if phenotype == NONE_LABEL else phenotype,
        "egfr": egfr,
        "alt_u_l": alt_u_l,
        "weight_kg": weight_kg,
        "smoker": lbl_to_bin(smoker_lbl),
        "comorbidity": None if comorbidity == NONE_LABEL else comorbidity,
        "concurrent_meds_count": concurrent_meds_count,
        "prior_failure": lbl_to_bin(prior_failure_lbl),
    }

    if predict_clicked:
        result = predict_patient(patient, artifacts)
        st.subheader("Prediction")
        st.success(f"**Recommendation:** {result['Recommendation']}")
        st.markdown(
            f"<div style='color:{recommendation_color(result['Recommendation'])};"
            f"font-weight:600;margin-top:-6px;margin-bottom:8px;'>"
            f"● {result['Recommendation']}</div>",
            unsafe_allow_html=True,
        )

        r1, r2 = st.columns(2)
        risk = result["Toxicity Risk"]
        eff = result["Effectiveness"]
        r1.metric("Toxicity Risk", f"{risk:.3f}", risk_label(risk))
        r1.markdown(
            f"<div style='color:{risk_color(risk)};font-weight:600;margin-top:-6px;'>"
            f"● {risk_label(risk)} risk</div>",
            unsafe_allow_html=True,
        )
        r2.metric("Effectiveness", f"{eff:.3f}")
        r2.markdown(
            f"<div style='color:{effectiveness_color(eff)};font-weight:600;"
            f"margin-top:-6px;'>● {effectiveness_label(eff)}</div>",
            unsafe_allow_html=True,
        )
        r1.progress(min(max(risk, 0.0), 1.0))
        r2.progress(min(max(eff, 0.0), 1.0))

    if suggest_clicked:
        st.subheader("Drug & Dosage Suggestions")
        if patient["indication"] is None:
            st.warning("Please select an indication to receive drug suggestions.")
        else:
            options = suggest_alternatives(patient, artifacts, top_n=3)
            if not options:
                st.warning("No valid alternatives available for this indication.")
            else:
                st.success(
                    f"Best option: **{options[0]['drug']}** — "
                    f"score {options[0]['score']}, dose {options[0]['dosage']}"
                )
                for i, opt in enumerate(options):
                    title = (
                        f"#{i + 1}  {opt['drug']}   ·   score {opt['score']}   ·   "
                        f"{opt['dosage']}"
                    )
                    with st.expander(title, expanded=(i == 0)):
                        cols = st.columns(4)
                        cols[0].metric("Effectiveness", f"{opt['effectiveness']:.3f}")
                        cols[0].markdown(
                            f"<div style='color:{effectiveness_color(opt['effectiveness'])};"
                            f"font-weight:600;margin-top:-6px;'>● "
                            f"{effectiveness_label(opt['effectiveness'])}</div>",
                            unsafe_allow_html=True,
                        )
                        cols[1].metric(
                            "Toxicity",
                            f"{opt['toxicity']:.3f}",
                            risk_label(opt["toxicity"]),
                        )
                        cols[1].markdown(
                            f"<div style='color:{risk_color(opt['toxicity'])};"
                            f"font-weight:600;margin-top:-6px;'>● "
                            f"{risk_label(opt['toxicity'])} risk</div>",
                            unsafe_allow_html=True,
                        )
                        cols[2].metric("Score", f"{opt['score']:.3f}")
                        cols[3].metric("Dosage", opt["dosage"])
                        rec_color = recommendation_color(opt["recommendation"])
                        st.markdown(
                            f"**Recommendation class:** "
                            f"<span style='color:{rec_color};font-weight:600;'>"
                            f"{opt['recommendation']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.write(f"**Dosage rationale:** {opt['dosage_explanation']}")

    st.divider()
    st.subheader("Model Validation on Pharmacogenomic Benchmarks")
    if st.button("Run benchmark validation"):
        results = validate_models(artifacts)
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            with st.expander(f"[{status}] {r['name']}", expanded=True):
                pred = r["prediction"]
                cols = st.columns(3)
                cols[0].metric("Recommendation", pred["Recommendation"])
                cols[0].markdown(
                    f"<div style='color:{recommendation_color(pred['Recommendation'])};"
                    f"font-weight:600;margin-top:-6px;'>● {pred['Recommendation']}</div>",
                    unsafe_allow_html=True,
                )
                cols[1].metric(
                    "Toxicity Risk",
                    f"{pred['Toxicity Risk']:.3f}",
                    risk_label(pred["Toxicity Risk"]),
                )
                cols[1].markdown(
                    f"<div style='color:{risk_color(pred['Toxicity Risk'])};"
                    f"font-weight:600;margin-top:-6px;'>● "
                    f"{risk_label(pred['Toxicity Risk'])} risk</div>",
                    unsafe_allow_html=True,
                )
                cols[2].metric("Effectiveness", f"{pred['Effectiveness']:.3f}")
                cols[2].markdown(
                    f"<div style='color:{effectiveness_color(pred['Effectiveness'])};"
                    f"font-weight:600;margin-top:-6px;'>● "
                    f"{effectiveness_label(pred['Effectiveness'])}</div>",
                    unsafe_allow_html=True,
                )
                for desc, ok, val in r["checks"]:
                    color = COLOR_GREEN if ok else COLOR_RED
                    mark = "PASS" if ok else "FAIL"
                    st.markdown(
                        f"<span style='color:{color};font-weight:600;'>"
                        f"[{mark}]</span> {desc} — observed: <code>{val}</code>",
                        unsafe_allow_html=True,
                    )


if __name__ == "__main__":
    main()
