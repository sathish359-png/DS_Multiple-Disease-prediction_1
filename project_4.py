import streamlit as st
import numpy as np
import os
import pickle

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define model paths safely
parkinsons_model_path = os.path.join(BASE_DIR, "parkinsons_model.pkl")
kidney_model_path = os.path.join(BASE_DIR, "kidney_model.pkl")
liver_model_path = os.path.join(BASE_DIR, "liver_model.pkl")

# Load models with error handling
@st.cache_resource
def load_models():
    models = {}
    
    # Parkinson's model
    if os.path.exists(parkinsons_model_path):
        with open(parkinsons_model_path, 'rb') as f:
            models['parkinsons'] = pickle.load(f)
        st.sidebar.success("✅ Parkinson's model loaded")
    else:
        st.sidebar.error(f"❌ Parkinson's model missing: {parkinsons_model_path}")
    
    # Kidney model
    if os.path.exists(kidney_model_path):
        with open(kidney_model_path, 'rb') as f:
            models['kidney'] = pickle.load(f)
        st.sidebar.success("✅ Kidney model loaded")
    else:
        st.sidebar.error(f"❌ Kidney model missing: {kidney_model_path}")
    
    # Liver model
    if os.path.exists(liver_model_path):
        with open(liver_model_path, 'rb') as f:
            models['liver'] = pickle.load(f)
        st.sidebar.success("✅ Liver model loaded")
    else:
        st.sidebar.error(f"❌ Liver model missing: {liver_model_path}")
    
    return models

models = load_models()

# App Title
st.title("🏥 Multiple Disease Prediction System")
st.write("This system predicts the risk of **Parkinson's Disease**, **Kidney Disease**, and **Liver Disease**.")

# Sidebar for disease selection
disease = st.sidebar.selectbox(
    "Select Disease to Predict:",
    ["Parkinson's Disease", "Kidney Disease", "Liver Disease"]
)

st.sidebar.write("---")
st.sidebar.write("### 📁 File Check")
st.sidebar.write(f"Script location: {BASE_DIR}")

# Main content based on selection
if disease == "Parkinson's Disease":
    st.header("🧠 Parkinson's Disease Prediction")
    
    if 'parkinsons' not in models:
        st.error("Parkinson's model not available. Place `parkinsons_model.pkl` in the same folder.")
        st.stop()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        mdvp_fo = st.number_input("MDVP:Fo(Hz)", min_value=70.0, max_value=260.0, value=120.0)
        mdvp_fhi = st.number_input("MDVP:Fhi(Hz)", min_value=90.0, max_value=260.0, value=150.0)
        mdvp_flo = st.number_input("MDVP:Flo(Hz)", min_value=60.0, max_value=250.0, value=100.0)
    
    with col2:
        jitter_percent = st.number_input("Jitter(%)", min_value=0.0, max_value=0.02, value=0.005, format="%.5f")
        jitter_abs = st.number_input("Jitter(Abs)", min_value=0.0, max_value=0.0002, value=0.00005, format="%.6f")
        rap = st.number_input("RAP", min_value=0.0, max_value=0.02, value=0.003, format="%.5f")
    
    with col3:
        ppq = st.number_input("PPQ", min_value=0.0, max_value=0.02, value=0.003, format="%.5f")
        ddp = st.number_input("DDP", min_value=0.0, max_value=0.05, value=0.01, format="%.5f")
        shimmer = st.number_input("Shimmer", min_value=0.0, max_value=0.2, value=0.03, format="%.5f")
    
    if st.button("🔮 Predict Parkinson's", type="primary"):
        try:
            # Create input array (⚠️ MUST match your training feature order exactly!)
            user_input = np.array([[mdvp_fo, mdvp_fhi, mdvp_flo, jitter_percent, 
                                    jitter_abs, rap, ppq, ddp, shimmer]])
            
            parkinsons_model = models['parkinsons']
            prediction = parkinsons_model.predict(user_input)
            probability = parkinsons_model.predict_proba(user_input)[0]
            
            col1, col2 = st.columns([3,1])
            with col1:
                if prediction[0] == 1:
                    st.error(f"⚠️ **High Risk** of Parkinson's Disease")
                else:
                    st.success(f"✅ **Low Risk** of Parkinson's Disease")
            with col2:
                st.metric("Risk Probability", f"{max(probability):.1%}")
            
            st.info(f"Probabilities: Low Risk={probability[0]:.1%} | High Risk={probability[1]:.1%}")
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            st.info("💡 Check if input features match your training data order.")

elif disease == "Kidney Disease":
    st.header("🫘 Kidney Disease Prediction")
    
    if 'kidney' not in models:
        st.error("Kidney model not available. Place `kidney_model.pkl` in the same folder.")
        st.stop()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        bp = st.number_input("Blood Pressure", min_value=50, max_value=200, value=80)
        sg = st.number_input("Specific Gravity", min_value=1.0, max_value=1.03, value=1.02, format="%.3f")
    
    with col2:
        al = st.number_input("Albumin", min_value=0, max_value=5, value=0)
        su = st.number_input("Sugar", min_value=0, max_value=5, value=0)
        bgr = st.number_input("Blood Glucose Random", min_value=20, max_value=500, value=120)
    
    with col3:
        bu = st.number_input("Blood Urea", min_value=10, max_value=200, value=40)
        sc = st.number_input("Serum Creatinine", min_value=0.0, max_value=15.0, value=1.0)
        hemo = st.number_input("Hemoglobin", min_value=3.0, max_value=18.0, value=12.0)
    
    if st.button("🔮 Predict Kidney Disease", type="primary"):
        try:
            user_input = np.array([[age, bp, sg, al, su, bgr, bu, sc, hemo]])
            
            kidney_model = models['kidney']
            prediction = kidney_model.predict(user_input)
            probability = kidney_model.predict_proba(user_input)[0]
            
            col1, col2 = st.columns([3,1])
            with col1:
                if prediction[0] == 1:
                    st.error(f"⚠️ **High Risk** of Kidney Disease")
                else:
                    st.success(f"✅ **Low Risk** of Kidney Disease")
            with col2:
                st.metric("Risk Probability", f"{max(probability):.1%}")
            
            st.info(f"Probabilities: Low Risk={probability[0]:.1%} | High Risk={probability[1]:.1%}")
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

elif disease == "Liver Disease":
    st.header("🦠 Liver Disease Prediction")
    
    if 'liver' not in models:
        st.error("Liver model not available. Place `liver_model.pkl` in the same folder.")
        st.stop()
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=40)
        gender = st.selectbox("Gender", ["Male", "Female"])
        total_bilirubin = st.number_input("Total Bilirubin", min_value=0.0, max_value=80.0, value=1.0)
        direct_bilirubin = st.number_input("Direct Bilirubin", min_value=0.0, max_value=20.0, value=0.3)
    
    with col2:
        alkaline_phosphotase = st.number_input("Alkaline Phosphotase", min_value=0, max_value=2500, value=200)
        alamine_aminotransferase = st.number_input("Alamine Aminotransferase", min_value=0, max_value=2500, value=30)
        aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase", min_value=0, max_value=5000, value=35)
        total_proteins = st.number_input("Total Proteins", min_value=0.0, max_value=10.0, value=7.0)
    
    albumin = st.number_input("Albumin", min_value=0.0, max_value=6.0, value=3.5)
    ag_ratio = st.number_input("A/G Ratio", min_value=0.0, max_value=3.0, value=1.0)
    
    if st.button("🔮 Predict Liver Disease", type="primary"):
        try:
            gender_encoded = 1 if gender == "Male" else 0
            user_input = np.array([[age, gender_encoded, total_bilirubin, direct_bilirubin,
                                    alkaline_phosphotase, alamine_aminotransferase,
                                    aspartate_aminotransferase, total_proteins, albumin, ag_ratio]])
            
            liver_model = models['liver']
            prediction = liver_model.predict(user_input)
            probability = liver_model.predict_proba(user_input)[0]
            
            col1, col2 = st.columns([3,1])
            with col1:
                if prediction[0] == 1:
                    st.error(f"⚠️ **High Risk** of Liver Disease")
                else:
                    st.success(f"✅ **Low Risk** of Liver Disease")
            with col2:
                st.metric("Risk Probability", f"{max(probability):.1%}")
            
            st.info(f"Probabilities: Low Risk={probability[0]:.1%} | High Risk={probability[1]:.1%}")
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# Footer
st.write("---")
st.caption("🏗️ Built with Streamlit | 🤖 Models: XGBoost | ⚙️ Data: Preprocessed with StandardScaler")
st.caption("💡 **Files needed**: parkinsons_model.pkl, kidney_model.pkl, liver_model.pkl (same folder as this script)")
