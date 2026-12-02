import streamlit as st
import streamlit.components.v1 as components
import pickle
import numpy as np
import pandas as pd
import os
import plotly.graph_objects as go

# ------------------------------------------------------
# Load model and scaler
# ------------------------------------------------------
model_path = "heart-disease-model.pkl"

if not os.path.exists(model_path):
    st.error("Model file not found! Please ensure 'heart-disease-model.pkl' is in the same folder as app.py.")
    st.stop()

with open(model_path, "rb") as file:
    model, scaler = pickle.load(file)

# ------------------------------------------------------
# App configuration
# ------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="🫀",
    layout="wide"
)

# ------------------------------------------------------
# Inject JavaScript to enable continuous holding on + / - buttons
# ------------------------------------------------------
components.html(
    """
    <script>
    (function attachLongPress() {
        const targetDoc = window.parent.document;
        if (targetDoc._longPressAttached) return;
        targetDoc._longPressAttached = true;

        let holdTimer = null;
        let delayTimer = null;

        function stopHold() {
            if (delayTimer) { clearTimeout(delayTimer); delayTimer = null; }
            if (holdTimer) { clearInterval(holdTimer); holdTimer = null; }
        }

        targetDoc.addEventListener('mousedown', function(e) {
            const btn = e.target.closest('button[data-testid="stNumberInputStepUp"], button[data-testid="stNumberInputStepDown"], button[aria-label*="Increase"], button[aria-label*="Decrease"]');
            if (!btn) return;

            stopHold();
            delayTimer = setTimeout(function() {
                holdTimer = setInterval(function() {
                    if (targetDoc.contains(btn)) {
                        btn.click();
                    } else {
                        stopHold();
                    }
                }, 60);
            }, 250);
        }, true);

        targetDoc.addEventListener('mouseup', stopHold, true);
        targetDoc.addEventListener('mouseleave', stopHold, true);

        targetDoc.addEventListener('touchstart', function(e) {
            const btn = e.target.closest('button[data-testid="stNumberInputStepUp"], button[data-testid="stNumberInputStepDown"], button[aria-label*="Increase"], button[aria-label*="Decrease"]');
            if (!btn) return;

            stopHold();
            delayTimer = setTimeout(function() {
                holdTimer = setInterval(function() {
                    if (targetDoc.contains(btn)) {
                        btn.click();
                    } else {
                        stopHold();
                    }
                }, 60);
            }, 250);
        }, { capture: true, passive: true });

        targetDoc.addEventListener('touchend', stopHold, true);
        targetDoc.addEventListener('touchcancel', stopHold, true);
    })();
    </script>
    """,
    height=0,
    width=0
)

st.title("🩺 Heart Disease Prediction System")
st.write("Enter the patient's clinical parameters to assess the likelihood of heart disease. *(Tip: You can press & hold + / - buttons to change numbers continuously)*")

st.markdown("---")

# ------------------------------------------------------
# Preset Sample Patient Profiles
# ------------------------------------------------------
st.subheader("⚡ Quick Load Patient Presets")

def set_preset(age, gender, bp, chol, fbs, cp, exang, maxhr, ecg, oldpeak, slope, vessels, thal):
    st.session_state['Age'] = age
    st.session_state['Gender_opt'] = gender
    st.session_state['RestingBp'] = bp
    st.session_state['Cholesterol'] = chol
    st.session_state['FastingBS_opt'] = fbs
    st.session_state['ChestPainType_opt'] = cp
    st.session_state['ExerciseAngina_opt'] = exang
    st.session_state['MaxHR'] = maxhr
    st.session_state['RestingECG_opt'] = ecg
    st.session_state['ST_Depression'] = oldpeak
    st.session_state['ST_Slope_opt'] = slope
    st.session_state['MajorVessels_opt'] = vessels
    st.session_state['Thalassemia_opt'] = thal

p_col1, p_col2, p_col3, p_col4 = st.columns([1, 1, 1, 1])

with p_col1:
    if st.button("🟢 Low-Risk Patient", use_container_width=True):
        set_preset(35, 'Female', 115, 175, 'No (≤ 120 mg/dL)', '3 - Asymptomatic', 'No', 175, '0 - Normal', 0.0, '0 - Upsloping', '0 vessels', '1 - Normal')

with p_col2:
    if st.button("🟡 Moderate-Risk Patient", use_container_width=True):
        set_preset(52, 'Male', 138, 230, 'No (≤ 120 mg/dL)', '1 - Atypical Angina', 'No', 145, '1 - ST-T Wave Abnormality', 1.0, '1 - Flat', '1 vessel', '2 - Fixed Defect')

with p_col3:
    if st.button("🔴 High-Risk Patient", use_container_width=True):
        set_preset(65, 'Male', 160, 290, 'Yes (> 120 mg/dL)', '0 - Typical Angina', 'Yes', 105, '2 - Left Ventricular Hypertrophy', 2.8, '2 - Downsloping', '2 vessels', '3 - Reversible Defect')

with p_col4:
    if st.button("🔄 Reset Defaults", use_container_width=True):
        set_preset(55, 'Male', 130, 240, 'No (≤ 120 mg/dL)', '0 - Typical Angina', 'No', 140, '0 - Normal', 1.5, '0 - Upsloping', '0 vessels', '1 - Normal')

st.markdown("---")

# ------------------------------------------------------
# Initialize session state variables if not present
# ------------------------------------------------------
defaults = {
    'Age': 55,
    'Gender_opt': 'Male',
    'RestingBp': 130,
    'Cholesterol': 240,
    'FastingBS_opt': 'No (≤ 120 mg/dL)',
    'ChestPainType_opt': '0 - Typical Angina',
    'ExerciseAngina_opt': 'No',
    'MaxHR': 140,
    'RestingECG_opt': '0 - Normal',
    'ST_Depression': 1.5,
    'ST_Slope_opt': '0 - Upsloping',
    'MajorVessels_opt': '0 vessels',
    'Thalassemia_opt': '1 - Normal'
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ------------------------------------------------------
# Categorical columns used during training
# ------------------------------------------------------
categorical_cols = [
    'Gender', 'ChestPainType', 'FastingBS', 'RestingECG',
    'ExerciseAngina', 'ST_Slope', 'MajorVessels', 'Thalassemia'
]

# ------------------------------------------------------
# Collect user inputs with Clinical Warnings
# ------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Patient Profile")
    Age = st.number_input('Age (years)', min_value=1, max_value=120, key='Age', step=1)
    Gender_opt = st.selectbox('Gender', ['Male', 'Female'], key='Gender_opt')
    
    st.subheader("🩸 Vitals & Blood Tests")
    RestingBp = st.number_input('Resting Blood Pressure (mm Hg)', min_value=50, max_value=250, key='RestingBp', step=1)
    if RestingBp > 130:
        st.caption("⚠️ **Clinical Alert**: Elevated / High Blood Pressure (>130 mm Hg)")
    
    Cholesterol = st.number_input('Serum Cholesterol (mg/dL)', min_value=80, max_value=600, key='Cholesterol', step=1)
    if Cholesterol > 200:
        st.caption("⚠️ **Clinical Alert**: High Cholesterol level (>200 mg/dL)")

    FastingBS_opt = st.selectbox('Fasting Blood Sugar (> 120 mg/dL)', ['No (≤ 120 mg/dL)', 'Yes (> 120 mg/dL)'], key='FastingBS_opt')
    if 'Yes' in FastingBS_opt:
        st.caption("⚠️ **Clinical Alert**: Elevated Fasting Blood Sugar (>120 mg/dL)")

with col2:
    st.subheader("🫀 Cardiac Symptoms")
    ChestPainType_opt = st.selectbox(
        'Chest Pain Type',
        ['0 - Typical Angina', '1 - Atypical Angina', '2 - Non-Anginal Pain', '3 - Asymptomatic'],
        key='ChestPainType_opt'
    )
    ExerciseAngina_opt = st.selectbox('Exercise-Induced Angina', ['No', 'Yes'], key='ExerciseAngina_opt')
    if ExerciseAngina_opt == 'Yes':
        st.caption("⚠️ **Clinical Alert**: Exercise-induced angina present")

    MaxHR = st.number_input('Maximum Heart Rate Achieved (bpm)', min_value=60, max_value=230, key='MaxHR', step=1)
    if MaxHR < 120:
        st.caption("⚠️ **Clinical Alert**: Reduced maximum heart rate (<120 bpm)")

with col3:
    st.subheader("📉 ECG & Diagnostic Tests")
    RestingECG_opt = st.selectbox(
        'Resting ECG Results',
        ['0 - Normal', '1 - ST-T Wave Abnormality', '2 - Left Ventricular Hypertrophy'],
        key='RestingECG_opt'
    )
    if 'Normal' not in RestingECG_opt:
        st.caption("⚠️ **Clinical Alert**: Abnormal Resting ECG detected")

    ST_Depression = st.number_input('ST Depression (oldpeak)', min_value=0.0, max_value=10.0, key='ST_Depression', step=0.1, format="%.1f")
    if ST_Depression >= 1.5:
        st.caption("⚠️ **Clinical Alert**: Significant ST depression (≥1.5)")

    ST_Slope_opt = st.selectbox(
        'ST Slope',
        ['0 - Upsloping', '1 - Flat', '2 - Downsloping'],
        key='ST_Slope_opt'
    )
    MajorVessels_opt = st.selectbox('Major Vessels (0–3)', ['0 vessels', '1 vessel', '2 vessels', '3 vessels'], key='MajorVessels_opt')
    if '0 vessels' not in MajorVessels_opt:
        st.caption("⚠️ **Clinical Alert**: Major vessel fluoroscopy blockage detected")

    Thalassemia_opt = st.selectbox(
        'Thalassemia',
        ['1 - Normal', '2 - Fixed Defect', '3 - Reversible Defect'],
        key='Thalassemia_opt'
    )

# ------------------------------------------------------
# Map user selection back to numerical values
# ------------------------------------------------------
Gender = 1 if Gender_opt == 'Male' else 0
FastingBS = 1 if 'Yes' in FastingBS_opt else 0
ExerciseAngina = 1 if ExerciseAngina_opt == 'Yes' else 0
ChestPainType = int(ChestPainType_opt.split(' ')[0])
RestingECG = int(RestingECG_opt.split(' ')[0])
ST_Slope = int(ST_Slope_opt.split(' ')[0])
MajorVessels = int(MajorVessels_opt.split(' ')[0])
Thalassemia = int(Thalassemia_opt.split(' ')[0])

input_dict = {
    'Age': Age,
    'Gender': Gender,
    'ChestPainType': ChestPainType,
    'RestingBp': RestingBp,
    'Cholesterol': Cholesterol,
    'FastingBS': FastingBS,
    'RestingECG': RestingECG,
    'MaxHR': MaxHR,
    'ExerciseAngina': ExerciseAngina,
    'ST_Depression': ST_Depression,
    'ST_Slope': ST_Slope,
    'MajorVessels': MajorVessels,
    'Thalassemia': Thalassemia
}

# ------------------------------------------------------
# Preprocess input
# ------------------------------------------------------
input_df = pd.DataFrame([input_dict])
input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

expected_features = model.feature_names_in_
input_encoded = input_encoded.reindex(columns=expected_features, fill_value=0)

scaler_features = list(scaler.feature_names_in_) if hasattr(scaler, 'feature_names_in_') else ['Age', 'RestingBp', 'Cholesterol', 'MaxHR', 'ST_Depression']
input_encoded[scaler_features] = scaler.transform(input_encoded[scaler_features])

st.markdown("---")

# ------------------------------------------------------
# Prediction and explanation
# ------------------------------------------------------
if st.button('🩺 Predict Heart Disease Risk', use_container_width=True, type="primary"):
    try:
        prediction = model.predict(input_encoded)[0]
    except Exception as e:
        st.error(f'Prediction failed: {e}')
        st.stop()

    disease_prob = None
    if hasattr(model, 'predict_proba'):
        try:
            prob_arr = model.predict_proba(input_encoded)[0]
            if prob_arr.shape and len(prob_arr) >= 2:
                disease_prob = float(prob_arr[0])
        except Exception:
            disease_prob = None

    is_high_risk = (prediction == 0) or (disease_prob is not None and disease_prob >= 0.5)

    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.markdown("### 📊 Prediction Diagnosis")
        if is_high_risk:
            st.error("⚠️ **High Risk of Heart Disease Detected**\nPlease consult a medical professional or cardiologist for thorough evaluation.")
        else:
            st.success("✅ **Low Risk / No Heart Disease Detected**\nPatient clinical metrics fall within normal ranges.")

    with res_col2:
        if disease_prob is not None:
            prob_pct = disease_prob * 100
            
            # Create Plotly Gauge Meter
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_pct,
                number = {'suffix': "%", 'font': {'size': 32}},
                title = {'text': "Heart Disease Risk Level", 'font': {'size': 18}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "#2C3E50", 'thickness': 0.25},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "#BDC3C7",
                    'steps': [
                        {'range': [0, 35], 'color': '#2ECC71'},    # Green
                        {'range': [35, 65], 'color': '#F39C12'},   # Orange / Yellow
                        {'range': [65, 100], 'color': '#E74C3C'}   # Red
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': prob_pct
                    }
                }
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------
    # Key Factors & Summary
    # ------------------------------------------------------
    st.markdown("### 📋 Risk Factor Analysis & Summary")
    
    summary_lines = []
    summary_lines.append(f"**Patient Summary**: Age {Age}, {Gender_opt}, Cholesterol: {Cholesterol} mg/dL, Resting BP: {RestingBp} mm Hg.")
    if disease_prob is not None:
        summary_lines.append(f"**Estimated Disease Risk**: {disease_prob*100:.1f}%")

    try:
        feature_names = list(expected_features)
        if hasattr(model, 'feature_importances_'):
            importances = np.array(model.feature_importances_)
        elif hasattr(model, 'coef_'):
            coef = np.array(model.coef_)
            coef = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            importances = coef.flatten()
        else:
            importances = np.ones(len(feature_names))

        per_feature = {}
        for fname, imp in zip(feature_names, importances):
            orig = fname.split('_')[0] if '_' in fname else fname
            per_feature[orig] = per_feature.get(orig, 0.0) + float(imp)

        sorted_feats = sorted(per_feature.items(), key=lambda x: x[1], reverse=True)[:4]

        summary_lines.append("\n**Top Influential Features for Prediction:**")
        for name, score in sorted_feats:
            val = input_dict.get(name, 'N/A')
            note = ''
            if name == 'Age' and float(val) >= 50:
                note = ' (Age ≥ 50 is a common risk factor)'
            elif name == 'Cholesterol' and float(val) > 200:
                note = ' (Elevated cholesterol level)'
            elif name == 'RestingBp' and float(val) > 130:
                note = ' (Elevated blood pressure)'
            elif name == 'MaxHR' and float(val) < 120:
                note = ' (Reduced max heart rate)'
            elif name == 'ST_Depression' and float(val) > 1.5:
                note = ' (Significant ST depression)'
            elif name in ['ExerciseAngina', 'FastingBS'] and int(val) == 1:
                note = ' (Positive risk factor)'
            elif name == 'MajorVessels' and int(val) > 0:
                note = f' ({val} vessel(s) affected)'

            summary_lines.append(f"- **{name}**: `{val}`{note}")

    except Exception as e:
        summary_lines.append(f"*(Note: Could not calculate feature importance ranking: {e})*")

    st.info('\n\n'.join(summary_lines))

st.markdown('---')
st.caption('Developed by **Madhav Gopal** | © 2025 | Machine Learning Project')
