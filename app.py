import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

try:
    model = joblib.load("diabetes_model.pkl")
except FileNotFoundError:
    st.error("❌ diabetes_model.pkl file not found!")
    st.stop()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stButton button {
    width: 100%;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🩺 Diabetes Prediction")

st.sidebar.info("""
Machine Learning Project

Dataset:
Pima Indians Diabetes Dataset

Algorithm:
Random Forest Classifier
""")

# ---------------- TITLE ----------------

st.title("🩺 Diabetes Prediction System")

st.markdown("""
Predict whether a patient is diabetic or non-diabetic using Machine Learning.
""")

# ---------------- METRICS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "Random Forest")

with col2:
    st.metric("Dataset Rows", "768")

with col3:
    st.metric("Features", "8")

# ---------------- TABS ----------------

tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "About Project",
    "Feature Importance"
])

# =====================================================
# TAB 1
# =====================================================

with tab1:

    st.header("Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=1
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0,
            max_value=300,
            value=120
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0,
            max_value=200,
            value=70
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0,
            max_value=100,
            value=20
        )

    with col2:

        insulin = st.number_input(
            "Insulin",
            min_value=0,
            max_value=900,
            value=80
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=25.0
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

    # ---------------- PREDICTION ----------------

    if st.button("🔍 Predict Diabetes"):

        if glucose == 0 or bmi == 0:
            st.warning("⚠️ Glucose and BMI cannot be 0")
            st.stop()

        features = np.array([[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age
        ]])

        prediction = model.predict(features)

        probability = model.predict_proba(features)

        risk_score = probability[0][1] * 100
        confidence = np.max(probability[0]) * 100

        st.subheader("Prediction Result")

        st.progress(int(risk_score))

        st.write(f"**Risk Score:** {risk_score:.2f}%")
        st.write(f"**Confidence:** {confidence:.2f}%")

        if prediction[0] == 1:

            st.error(
                f"⚠️ High Risk of Diabetes ({risk_score:.2f}%)"
            )

            st.info(
                "💡 Recommendation: Consult a healthcare professional."
            )

        else:

            st.success(
                f"✅ Low Risk of Diabetes ({risk_score:.2f}%)"
            )

            st.info(
                "💡 Maintain healthy diet and regular exercise."
            )

# =====================================================
# TAB 2
# =====================================================

with tab2:

    st.header("About Project")

    st.write("""
This project predicts whether a patient is diabetic or non-diabetic
using Machine Learning.

### Dataset
Pima Indians Diabetes Dataset

### Features Used
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

### Algorithm
Random Forest Classifier

### Purpose
Assist in early diabetes risk assessment.
""")

# =====================================================
# TAB 3
# =====================================================

with tab3:

    st.header("Feature Importance")

    try:

        feature_names = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DPF",
            "Age"
        ]

        importance = model.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature")
        )

        st.dataframe(
            importance_df,
            use_container_width=True
        )

    except:
        st.warning(
            "Feature importance not available for this model."
        )

# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "Built with Python, Scikit-Learn & Streamlit | Prasaniya"
)