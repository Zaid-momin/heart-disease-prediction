"""Streamlit dashboard. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from agents import Pipeline


@st.cache_resource
def get_pipeline():
    return Pipeline()


st.title("Heart Disease Risk Prediction")
st.caption("A student demo on 303 patient records. Not for medical use.")
pipeline = get_pipeline()

with st.form("patient"):
    left, right = st.columns(2)
    age = left.number_input("Age", 20, 90, 54)
    sex = left.selectbox("Sex", [1, 0], format_func={1: "Male", 0: "Female"}.get)
    cp = left.selectbox("Chest pain type", [1, 2, 3, 4], index=3, format_func={
        1: "Typical angina", 2: "Atypical angina",
        3: "Non-anginal", 4: "No symptoms"}.get)
    trestbps = left.number_input("Resting blood pressure", 80, 220, 130)
    chol = left.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = left.selectbox("Fasting sugar above 120", [0, 1])
    restecg = left.selectbox("Resting ECG result", [0, 1, 2])
    thalach = right.number_input("Maximum heart rate", 60, 220, 150)
    exang = right.selectbox("Chest pain during exercise", [0, 1])
    oldpeak = right.number_input("ST depression", 0.0, 7.0, 1.0, 0.1)
    slope = right.selectbox("ST slope", [1, 2, 3])
    ca = right.selectbox("Major vessels seen (0-3)", [0, 1, 2, 3])
    thal = right.selectbox("Thalassemia test", [3, 6, 7], format_func={
        3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}.get)
    submitted = st.form_submit_button("Predict")

if submitted:
    patient = pd.DataFrame([{
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal}])
    probability, effects = pipeline.run(patient)

    st.metric("Model's estimated risk", f"{probability:.0%}")
    st.subheader("What pushed this prediction")
    st.caption("Above zero raised the risk; below zero lowered it.")
    st.bar_chart(effects.head(6))

    st.subheader("Patient compared with a typical record")
    names = ["age", "trestbps", "chol", "thalach"]
    st.dataframe(pd.DataFrame({"patient": patient.iloc[0][names],
                               "typical": pipeline.typical[names]}))

    report = f"Estimated risk: {probability:.0%}\n\nMain factors:\n" + "\n".join(
        f"- {name}: {value:+.2f}" for name, value in effects.head(5).items())
    st.download_button("Download report", report, "report.txt")

with st.expander("Model performance on unseen test data"):
    st.write("Neural network", pipeline.scores)
    st.write("Logistic regression baseline", pipeline.baseline_scores)
    st.write("Confusion matrix [[TN, FP], [FN, TP]]", str(pipeline.confusion))
