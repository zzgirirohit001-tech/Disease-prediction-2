# streamlit_app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import plotly.graph_objs as go

# -------------------------
# Configuration / filenames
# -------------------------
DIABETES_MODEL_FILE = "rf_diabetes_model.pkl"
DIABETES_SCALER_FILE = "scaler_diabetes.pkl"

CARDIO_MODEL_FILE = "rf_cardio_model.pkl"
CARDIO_SCALER_FILE = "scaler_cardio.pkl"

# features expected (these match the trained objects you inspected earlier)
DIABETES_FEATURES = ['pregnancies', 'glucose', 'bloodpressure', 'skinthickness', 'insulin', 'bmi', 'dpf', 'age']
CARDIO_FEATURES = ['age', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active']

# -------------------------
# Helper functions
# -------------------------
def load_pickle(path):
    try:
        return joblib.load(path)
    except Exception as e:
        return None

def safe_predict_proba(model, scaler, features, feature_names):
    """
    Accepts model (sklearn), scaler (or None), features dict mapping feature->value,
    and returns probability for positive class as float in [0,1]
    """
    X = pd.DataFrame([{k: features.get(k, np.nan) for k in feature_names}])
    # if scaler exists and supports transform
    if scaler is not None:
        try:
            X_scaled = scaler.transform(X)
        except Exception:
            # fallback: try to coerce numeric and fillna
            X_scaled = X.fillna(0).values
    else:
        X_scaled = X.fillna(0).values

    if model is None:
        return None

    try:
        proba = model.predict_proba(X_scaled)
        # assume positive class is index 1
        pos = float(proba[0][1])
        return pos
    except Exception:
        # fallback: try predict and return 0 or 1 as probability
        try:
            pred = model.predict(X_scaled)[0]
            return float(pred)
        except Exception:
            return None

def gauge_figure(percentage, title):
    # percentage is 0..100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=percentage,
        number={"suffix":"%","font":{"size":32}},
        title={"text": title, "font":{"size":18}},
        gauge={
            "axis": {"range":[0,100]},
            "bar": {"color":"#1f77b4"},
            "steps": [
                {"range":[0,33], "color":"#ef553b"},
                {"range":[33,66], "color":"#ffa15a"},
                {"range":[66,100], "color":"#00cc96"},
            ],
        }
    ))
    fig.update_layout(height=300, margin={"l":20,"r":20,"t":30,"b":10})
    return fig

def maybe_show_model_info(model, scaler, expander):
    with expander:
        if model is None and scaler is None:
            st.warning("No model or scaler loaded.")
            return
        if model is not None:
            st.subheader("Model info")
            try:
                st.write("n_features_in_:", getattr(model, "n_features_in_", "unknown"))
                st.write("n_estimators:", getattr(model, "n_estimators", "N/A"))
                st.write("classes_:", getattr(model, "classes_", "N/A"))
            except Exception:
                st.write("Couldn't print model attributes.")
        if scaler is not None:
            st.subheader("Scaler info")
            try:
                st.write("n_features_in_:", getattr(scaler, "n_features_in_", "unknown"))
                st.write("feature_names_in_:", getattr(scaler, "feature_names_in_", "unknown"))
            except Exception:
                st.write("Couldn't print scaler attributes.")

# -------------------------
# Load models / scalers
# -------------------------
diabetes_model = load_pickle(DIABETES_MODEL_FILE)
diabetes_scaler = load_pickle(DIABETES_SCALER_FILE)
cardio_model = load_pickle(CARDIO_MODEL_FILE)
cardio_scaler = load_pickle(CARDIO_SCALER_FILE)

# -------------------------
# Streamlit page config + CSS
# -------------------------
st.set_page_config(page_title="Chronic Disease Pre-screening", page_icon="❤", layout="wide")

# hide default streamlit menu/footer
hide_style = """
    <style>
      #MainMenu {visibility: hidden;}
      footer {visibility: hidden;}
      .stApp { background-color: #0f1724; color: #fff; }
      .title {text-align:center;}
    </style>
"""
st.markdown(hide_style, unsafe_allow_html=True)

# header
st.markdown("<div style='text-align:center; padding-top:8px;'>", unsafe_allow_html=True)
st.markdown("<h1 style='margin:0; color: white; font-size:44px;'>Chronic Disease Pre-screening Tool</h1>", unsafe_allow_html=True)
st.markdown("<p style='margin:4px 0 12px 0; color:#bfc7d6;'>Quick demo for diabetes & cardiovascular risk. Not a medical diagnosis.</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# --------------
# Main UI layout
# --------------
col1, col2 = st.columns([1,1], gap="large")

# Left column: Diabetes
with col1:
    st.subheader("🩺 Diabetes Risk")
    # demo checkbox
    demo_diab = st.checkbox("Use demo sample for diabetes", value=False)

    # inputs (tight vertical layout)
    with st.form(key="diab_form"):
        c1, c2 = st.columns(2)
        with c1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0 if not demo_diab else 1, step=1)
            age = st.number_input("Age", min_value=0, max_value=120, value=30 if not demo_diab else 45, step=1)
            glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=500.0, value=100.0 if not demo_diab else 150.0, format="%.1f")
            bloodpressure = st.number_input("Blood Pressure (mmHg)", min_value=0.0, max_value=300.0, value=80.0 if not demo_diab else 90.0, format="%.1f")
        with c2:
            skinthickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=0.0 if not demo_diab else 20.0, format="%.1f")
            insulin = st.number_input("Insulin", min_value=0.0, max_value=1000.0, value=0.0 if not demo_diab else 100.0, format="%.1f")
            bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0 if not demo_diab else 32.0, format="%.1f")
            dpf = st.number_input("Diabetes pedigree function (dpf)", min_value=0.0, max_value=5.0, value=0.0 if not demo_diab else 0.5, format="%.2f")

        diab_submit = st.form_submit_button("Predict Diabetes")

# Right column: Cardiovascular
with col2:
    st.subheader("❤ Cardiovascular Risk")
    demo_cardio = st.checkbox("Use demo sample for cardio", value=False)

    with st.form(key="cardio_form"):
        r1, r2 = st.columns(2)
        with r1:
            age_c = st.number_input("Age", min_value=0, max_value=120, value=40 if not demo_cardio else 55, step=1, key="age_cardio")
            sex_text = st.selectbox("Sex", options=["Male", "Female"], index=0 if not demo_cardio else 1)
            height = st.number_input("Height (cm)", min_value=30, max_value=250, value=170 if not demo_cardio else 160, step=1)
            weight = st.number_input("Weight (kg)", min_value=2, max_value=300, value=70 if not demo_cardio else 80, step=1)
            ap_hi = st.number_input("Systolic BP (ap_hi)", min_value=50, max_value=300, value=120 if not demo_cardio else 140, step=1)
        with r2:
            ap_lo = st.number_input("Diastolic BP (ap_lo)", min_value=30, max_value=200, value=80 if not demo_cardio else 90, step=1)
            cholesterol = st.selectbox("Cholesterol (1=normal,2=above,3=high)", options=[1,2,3], index=0 if not demo_cardio else 2)
            gluc = st.selectbox("Glucose level (1=normal,2=above,3=high)", options=[1,2,3], index=0 if not demo_cardio else 2)
            smoke = st.radio("Smoking", options=["No","Yes"], index=0 if not demo_cardio else 1)
            alco = st.radio("Alcohol use", options=["No","Yes"], index=0 if not demo_cardio else 1)
            active = st.radio("Physically active", options=["Yes","No"], index=0 if not demo_cardio else 0)
        cardio_submit = st.form_submit_button("Predict Cardiovascular")

# -------------------------
# Predictions handling
# -------------------------

# Prepare diabetes features dict
diab_features = {
    'pregnancies': float(pregnancies if 'pregnancies' in locals() else 0),
    'glucose': float(glucose if 'glucose' in locals() else 0),
    'bloodpressure': float(bloodpressure if 'bloodpressure' in locals() else 0),
    'skinthickness': float(skinthickness if 'skinthickness' in locals() else 0),
    'insulin': float(insulin if 'insulin' in locals() else 0),
    'bmi': float(bmi if 'bmi' in locals() else 0),
    'dpf': float(dpf if 'dpf' in locals() else 0),
    'age': float(age if 'age' in locals() else 0),
}

# Prepare cardio features dict
cardio_features = {
    'age': float(age_c if 'age_c' in locals() else 0),
    'height': float(height if 'height' in locals() else 0),
    'weight': float(weight if 'weight' in locals() else 0),
    'ap_hi': float(ap_hi if 'ap_hi' in locals() else 120),
    'ap_lo': float(ap_lo if 'ap_lo' in locals() else 80),
    'cholesterol': int(cholesterol if 'cholesterol' in locals() else 1),
    'gluc': int(gluc if 'gluc' in locals() else 1),
    'smoke': 1 if (smoke == "Yes") else 0,
    'alco': 1 if (alco == "Yes") else 0,
    'active': 1 if (active == "Yes") else 0
}

# Run predictions when form buttons pressed
diab_result = None
cardio_result = None

if diab_submit:
    pos = safe_predict_proba(diabetes_model, diabetes_scaler, diab_features, DIABETES_FEATURES)
    diab_result = pos if pos is not None else None

if cardio_submit:
    pos = safe_predict_proba(cardio_model, cardio_scaler, cardio_features, CARDIO_FEATURES)
    cardio_result = pos if pos is not None else None

# -------------------------
# Results area (full width)
# -------------------------
st.markdown("---")
res_col1, res_col2 = st.columns(2, gap="large")

with res_col1:
    st.markdown("### Diabetes prediction")
    if diab_result is None:
        if diabetes_model is None:
            st.warning("Diabetes model not loaded. Place 'rf_diabetes_model.pkl' in the app folder to enable real predictions.")
        else:
            st.info("Enter values and click Predict Diabetes to see result.")
        # show demo gauge at 0
        fig = gauge_figure(0, "Diabetes Risk")
        st.plotly_chart(fig, use_container_width=True)
    else:
        percent = round(diab_result * 100, 1)
        fig = gauge_figure(percent, "Diabetes Risk")
        st.plotly_chart(fig, use_container_width=True)
        st.success(f"Estimated diabetes risk: {percent}%")
        if percent >= 50:
            st.error("Higher diabetes risk — consider clinical follow-up.")
        elif percent >= 20:
            st.warning("Moderate risk — consider lifestyle changes and screening.")
        else:
            st.info("Lower risk — maintain healthy habits.")

with res_col2:
    st.markdown("### Cardiovascular prediction")
    if cardio_result is None:
        if cardio_model is None:
            st.warning("Cardio model not loaded. Place 'rf_cardio_model.pkl' in the app folder to enable real predictions.")
        else:
            st.info("Enter values and click Predict Cardiovascular to see result.")
        fig = gauge_figure(0, "Cardiovascular Risk")
        st.plotly_chart(fig, use_container_width=True)
    else:
        percent = round(cardio_result * 100, 1)
        fig = gauge_figure(percent, "Cardiovascular Risk")
        st.plotly_chart(fig, use_container_width=True)
        st.success(f"Estimated cardiovascular risk: {percent}%")
        if percent >= 50:
            st.error("Higher cardiovascular risk — consider immediate clinical assessment.")
        elif percent >= 20:
            st.warning("Moderate risk — consider lifestyle changes and medical check-up.")
        else:
            st.info("Lower risk — keep healthy.")