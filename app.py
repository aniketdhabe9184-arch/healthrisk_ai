from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "evaluation.json"
DATA_PATH = ROOT / "data" / "diabetes_prediction_dataset.csv"

st.set_page_config(page_title="HealthRisk AI | Healthcare Analytics", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7fb; }
.block-container { padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1450px; }
[data-testid="stSidebar"] { background: #102a43; }
[data-testid="stSidebar"] * { color: #eef6fb !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .35rem .15rem; }
.hero { background: linear-gradient(115deg,#102a43 0%,#145b75 60%,#168b8b 100%); padding: 1.55rem 1.8rem; border-radius: 20px; color: white; margin-bottom: 1.15rem; box-shadow: 0 10px 30px rgba(16,42,67,.12); }
.hero h1 { font-family: Manrope,sans-serif; color: white; font-size: 2.05rem; font-weight: 800; margin: 0; }
.hero p { color: #d8edf4; margin: .35rem 0 0; font-size: .98rem; }
.kicker { color:#4f7184; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
.panel { background:white; border:1px solid #e4ebf2; border-radius:16px; padding:1rem 1.1rem; }
div[data-testid="stMetric"] { background:white; border:1px solid #e4ebf2; padding: .85rem 1rem; border-radius:14px; box-shadow:0 2px 8px rgba(15,40,70,.025); }
div[data-testid="stForm"] { background:white; border:1px solid #e4ebf2; padding:1.15rem; border-radius:16px; }
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] { background:#087e8b; border-color:#087e8b; }
.note { color:#647b8e; font-size:.86rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker" style="color:#b7e4e7">Healthcare analytics · Machine learning</div>
  <h1>🩺 HealthRisk AI</h1>
  <p>Diabetes & hypertension prediction dashboard · Local portfolio application</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline(name):
    path = MODEL_DIR / f"{name}_pipeline.joblib"
    return joblib.load(path) if path.exists() else None

@st.cache_data
def load_metrics():
    if REPORT_PATH.exists():
        with open(REPORT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_dataset_preview():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

models = {"diabetes": load_pipeline("diabetes"), "hypertension": load_pipeline("hypertension")}
metrics = load_metrics()
dataset = load_dataset_preview()

with st.sidebar:
    st.markdown("## HEALTHRISK AI")
    st.caption("LOCAL MACHINE-LEARNING DEMO")
    st.divider()
    page = st.radio("WORKSPACE", ["Risk assessment", "Dataset insights", "Model performance", "About project"], label_visibility="collapsed")
    st.divider()
    st.caption("Python  ·  Streamlit  ·  XGBoost")
    st.caption("Runs locally on your computer")

if page == "Risk assessment":
    st.markdown("### Patient risk assessment")
    st.markdown('<p class="note">Enter the profile details below. Both models return estimated probabilities based on patterns learned from the supplied dataset.</p>', unsafe_allow_html=True)
    with st.form("risk_form"):
        st.markdown("**1. Demographic information**")
        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("Gender", ["female", "male", "other"])
        with b:
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=45.0, step=1.0)
        with c:
            smoking = st.selectbox("Smoking history", ["never", "no info", "current", "former", "ever", "not current"])
        st.divider()
        st.markdown("**2. Health measurements**")
        a, b, c = st.columns(3)
        with a:
            bmi = st.number_input("BMI (kg/m²)", min_value=5.0, max_value=100.0, value=26.0, step=0.1)
        with b:
            hba1c = st.number_input("HbA1c level (%)", min_value=3.0, max_value=20.0, value=5.7, step=0.1)
        with c:
            glucose = st.number_input("Blood glucose (mg/dL)", min_value=30.0, max_value=600.0, value=110.0, step=1.0)
        st.divider()
        st.markdown("**3. Existing health conditions**")
        a, b = st.columns(2)
        with a:
            hypertension = st.selectbox("Existing hypertension status", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            heart_disease = st.selectbox("Existing heart disease", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        with b:
            diabetes = st.selectbox("Existing diabetes status", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            st.caption("Existing condition fields are inputs to the other condition's model.")
        submitted = st.form_submit_button("Calculate model estimates", type="primary", use_container_width=True)

    if submitted:
        patient = {"gender": gender, "age": age, "hypertension": hypertension,
                   "heart_disease": heart_disease, "smoking_history": smoking,
                   "bmi": bmi, "HbA1c_level": hba1c, "blood_glucose_level": glucose,
                   "diabetes": diabetes}
        output = []
        st.markdown("---")
        st.markdown("### Assessment results")
        left, right = st.columns(2)
        for target, col in [("diabetes", left), ("hypertension", right)]:
            with col:
                model = models[target]
                if model is None:
                    st.error(f"{target.title()} model file is missing. Run train_models.bat first.")
                    continue
                feature_names = list(model.feature_names_in_)
                X = pd.DataFrame([{name: patient[name] for name in feature_names}])
                probability = float(model.predict_proba(X)[0, 1])
                threshold = float(metrics.get(target, {}).get("decision_threshold", 0.5))
                predicted = int(probability >= threshold)
                st.markdown(f"#### {target.title()} model")
                st.metric("Estimated positive-class probability", f"{probability:.1%}")
                fig = go.Figure(go.Indicator(mode="gauge+number", value=probability * 100,
                    number={"suffix":"%", "font":{"size":27,"color":"#173b50"}},
                    gauge={"axis":{"range":[0,100],"tickwidth":1,"tickcolor":"#9ab0bf"},
                           "bar":{"color":"#087e8b"},"bgcolor":"white",
                           "steps":[{"range":[0,50],"color":"#edf4f7"},{"range":[50,100],"color":"#dceef0"}],
                           "threshold":{"line":{"color":"#d97706","width":3},"thickness":.8,"value":threshold*100}}))
                fig.update_layout(height=190, margin=dict(l=15,r=15,t=10,b=5), paper_bgcolor="rgba(0,0,0,0)", font_color="#173b50")
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
                st.info(f"Model classification: **{'Positive' if predicted else 'Negative'}** at the {threshold:.1%} decision threshold.")
                output.append({"Assessment": target.title(), "Estimated probability": round(probability, 5),
                               "Decision threshold": round(threshold, 5), "Model classification": "Positive" if predicted else "Negative"})
        if output:
            result_df = pd.DataFrame(output)
            st.download_button("Download assessment summary (CSV)", result_df.to_csv(index=False).encode("utf-8"),
                               file_name="healthrisk_ai_assessment.csv", mime="text/csv", use_container_width=True)
    st.warning("Educational portfolio demonstration only. This model is not a medical device and is not validated for diagnosis, screening, treatment, or clinical decisions. Model probabilities are not clinical risk scores. Consult a qualified healthcare professional for medical concerns.")

elif page == "Dataset insights":
    st.markdown("### Dataset overview")
    if dataset is None:
        st.info("Dataset file not found in the data folder. Model predictions will still work; add the CSV to data/ to view dataset insights.")
    else:
        total = len(dataset)
        a, b, c, d = st.columns(4)
        a.metric("Total records", f"{total:,}")
        b.metric("Features", str(dataset.shape[1] - 2))
        c.metric("Diabetes positive", f"{dataset['diabetes'].mean():.1%}")
        d.metric("Hypertension positive", f"{dataset['hypertension'].mean():.1%}")
        l, r = st.columns(2)
        with l:
            fig = px.pie(dataset, names="diabetes", title="Diabetes target distribution", hole=.58,
                         color_discrete_sequence=["#b8d8df", "#087e8b"])
            fig.update_layout(legend_title_text="Diabetes (0 = No, 1 = Yes)")
            st.plotly_chart(fig, use_container_width=True)
        with r:
            fig = px.pie(dataset, names="hypertension", title="Hypertension target distribution", hole=.58,
                         color_discrete_sequence=["#b8d8df", "#176b87"])
            fig.update_layout(legend_title_text="Hypertension (0 = No, 1 = Yes)")
            st.plotly_chart(fig, use_container_width=True)
        l, r = st.columns(2)
        with l:
            fig = px.histogram(dataset, x="age", color="diabetes", nbins=30, barmode="overlay",
                               title="Age distribution by diabetes status", opacity=.75,
                               color_discrete_sequence=["#a9cbd4", "#087e8b"])
            st.plotly_chart(fig, use_container_width=True)
        with r:
            fig = px.box(dataset, x="diabetes", y="HbA1c_level", color="diabetes",
                         title="HbA1c distribution by diabetes status", color_discrete_sequence=["#a9cbd4", "#087e8b"])
            st.plotly_chart(fig, use_container_width=True)
        with st.expander("Preview dataset"):
            st.dataframe(dataset.head(100), use_container_width=True)
        st.caption(f"Source file: data/{DATA_PATH.name} · Missing cells: {int(dataset.isna().sum().sum()):,} · Duplicate rows: {int(dataset.duplicated().sum()):,}")

elif page == "Model performance":
    st.markdown("### Model evaluation")
    st.markdown('<p class="note">Performance is measured on a held-out test partition. The decision threshold is selected on a separate validation partition.</p>', unsafe_allow_html=True)
    if not metrics:
        st.error("Evaluation report is missing. Run train_models.bat to train both models.")
    else:
        for target in ["diabetes", "hypertension"]:
            if target not in metrics: continue
            m = metrics[target]
            st.markdown(f"#### {target.title()} prediction")
            a,b,c,d,e = st.columns(5)
            a.metric("Accuracy", f"{m['accuracy']:.1%}")
            b.metric("Precision", f"{m['precision']:.1%}")
            c.metric("Recall", f"{m['recall']:.1%}")
            d.metric("F1 score", f"{m['f1']:.1%}")
            e.metric("ROC-AUC", f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "N/A")
            cm = pd.DataFrame(m["confusion_matrix"], index=["Actual: No", "Actual: Yes"], columns=["Predicted: No", "Predicted: Yes"])
            fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Teal",
                            title="Confusion matrix · actual rows × predicted columns")
            fig.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Rows used: {m['rows_used']:,} · Decision threshold: {m['decision_threshold']:.3f} · Features: {', '.join(m['features'])}")
            st.divider()
        st.warning("The hypertension model has limited precision on this test split. Many positive predictions are false positives. Accuracy alone is not sufficient to judge model usefulness, particularly with imbalanced outcomes.")

else:
    st.markdown("### About this project")
    st.write("HealthRisk AI is an end-to-end machine-learning portfolio project built using the supplied diabetes prediction dataset. It demonstrates data validation, preprocessing, model training, evaluation, and an interactive local dashboard.")
    st.markdown("**Workflow**")
    st.markdown("1. Load and validate the source dataset.\n2. Prepare categorical and numerical features.\n3. Train separate XGBoost classification pipelines for diabetes and hypertension.\n4. Select decision thresholds using validation data.\n5. Evaluate both models on a held-out test set.\n6. Serve model estimates through this Streamlit dashboard.")
    st.markdown("**Technology stack**")
    st.write("Python · Pandas · NumPy · scikit-learn · XGBoost · Streamlit · Plotly · Joblib")
    st.info("The diabetes model uses the dataset's diabetes column as its target. The hypertension model uses the hypertension column as its target. This dataset is not a substitute for representative clinical validation.")
