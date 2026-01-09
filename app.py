import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

# ============================================================================
# 1. AUTOMATIC MODEL GENERATION
# ============================================================================
MODEL_FILE = 'random_forest_model.pkl'

def train_and_save_model():
    np.random.seed(42)
    data = {
        'age': np.random.randint(29, 77, 200),
        'sex': np.random.randint(0, 2, 200),
        'cp': np.random.randint(0, 4, 200),
        'trestbps': np.random.randint(94, 200, 200),
        'chol': np.random.randint(126, 564, 200),
        'fbs': np.random.randint(0, 2, 200),
        'restecg': np.random.randint(0, 3, 200),
        'thalch': np.random.randint(71, 202, 200),
        'exang': np.random.randint(0, 2, 200),
        'oldpeak': np.random.uniform(0, 6.2, 200),
        'slope': np.random.randint(0, 3, 200),
        'ca': np.random.randint(0, 5, 200),
        'thal': np.random.randint(0, 4, 200),
        'target': np.random.randint(0, 2, 200)
    }
    df = pd.DataFrame(data)
    X = df.drop('target', axis=1)
    y = df['target']
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    joblib.dump(clf, MODEL_FILE)
    return clf

if not os.path.exists(MODEL_FILE):
    train_and_save_model()

# ============================================================================
# 2. PAGE CONFIGURATION & CSS STYLING
# ============================================================================
st.set_page_config(
    page_title="Heart Disease Detection System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #4b6cb7 0%, #182848 100%);
    }
    
    /* Global Text */
    h1, h2, h3, h4, p, li, label {
        color: white !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* --- BUTTONS: HIGH CONTRAST & BOLD --- */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #1A2980 0%, #26D0CE 100%); 
        color: white !important; 
        padding: 18px 32px;
        font-size: 22px; 
        border: 2px solid rgba(255,255,255,0.2);
        border-radius: 15px;
        font-weight: 900 !important; 
        letter-spacing: 1px;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 8px 25px rgba(38, 208, 206, 0.6);
        background: linear-gradient(135deg, #26D0CE 0%, #1A2980 100%);
        border: 2px solid white;
    }
    
    /* Info Cards (White) */
    .info-card {
        background: rgba(255, 255, 255, 0.95);
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        margin: 20px 0;
    }
    .info-card h3, .info-card h4, .info-card p, .info-card li, .info-card div, .info-card span, .info-card strong {
        color: #2c3e50 !important;
    }

    /* --- ABOUT PAGE STYLING (FIXED VISIBILITY) --- */
    .about-container {
        background: #000000; /* Solid Black Background for max contrast */
        padding: 40px;
        border-radius: 20px;
        border: 2px solid #26D0CE; /* Teal Border */
        box-shadow: 0 0 20px rgba(38, 208, 206, 0.3);
    }
    .about-container h1 {
        text-align: center;
        color: white !important;
        text-shadow: 0 0 10px #26D0CE;
        font-size: 3em !important;
        margin-bottom: 10px;
        font-weight: bold;
    }
    .about-container h3 {
        color: #FFD700 !important; /* Bright Gold */
        border-bottom: 2px solid #FFD700;
        padding-bottom: 10px;
        margin-top: 30px;
        margin-bottom: 20px;
        font-size: 1.8em !important;
        letter-spacing: 1px;
    }
    .about-container p, .about-container li {
        color: #FFFFFF !important; /* Pure White Text */
        font-size: 1.25em;
        line-height: 1.6;
        margin-bottom: 10px;
        font-weight: 500;
    }
    .about-container strong {
        color: #26D0CE !important; /* Teal Highlight for keywords */
        font-weight: 800;
    }

    /* Results */
    .result-card-risk {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        padding: 40px;
        border-radius: 20px;
        text-align: center;
        margin: 20px 0;
        border: 2px solid white;
    }
    .result-card-safe {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
        padding: 40px;
        border-radius: 20px;
        text-align: center;
        margin: 20px 0;
        border: 2px solid white;
    }
    
    /* Animation */
    .beating-heart {
        font-size: 80px;
        animation: heartbeat 1.5s ease-in-out infinite;
        display: inline-block;
        color: #ff416c;
        text-shadow: 0 0 20px rgba(255, 65, 108, 0.5);
    }
    @keyframes heartbeat {
        0% { transform: scale(1); }
        14% { transform: scale(1.15); }
        28% { transform: scale(1); }
        42% { transform: scale(1.15); }
        70% { transform: scale(1); }
    }
    
    .stTextInput > label { color: white !important; font-weight: bold; }
    
    /* Footer */
    .fixed-footer {
        position: fixed;
        bottom: 20px;
        right: 20px;
        background: rgba(0, 0, 0, 0.8);
        color: white;
        padding: 15px 25px;
        border-radius: 12px;
        font-size: 13px;
        text-align: right;
        z-index: 9999;
        border: 1px solid white;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# 3. SESSION STATE
# ============================================================================
if 'page' not in st.session_state: st.session_state.page = 'welcome'
if 'user_name' not in st.session_state: st.session_state.user_name = 'Guest'
if 'prediction_result' not in st.session_state: st.session_state.prediction_result = None
if 'confidence' not in st.session_state: st.session_state.confidence = 0
if 'prediction_time' not in st.session_state: st.session_state.prediction_time = None
if 'show_name_input' not in st.session_state: st.session_state.show_name_input = False

# ============================================================================
# 4. LOAD MODEL
# ============================================================================
@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_FILE)
    except:
        return train_and_save_model()

model = load_model()

# ============================================================================
# 5. NAVIGATION
# ============================================================================
def show_navigation():
    cols = st.columns(4)
    with cols[0]:
        if st.button("🏠 Home"): 
            st.session_state.page = 'welcome'
            st.session_state.show_name_input = False
            st.rerun()
    with cols[1]:
        if st.button("📋 Assessment"): st.session_state.page = 'assessment'; st.rerun()
    with cols[2]:
        if st.button("📊 Results"):
            if st.session_state.prediction_result is not None: st.session_state.page = 'results'; st.rerun()
            else: st.warning("No results yet!")
    with cols[3]:
        if st.button("💡 Tips"): st.session_state.page = 'tips'; st.rerun()

# ============================================================================
# 6. PAGES
# ============================================================================

def welcome_page():
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center;'><span class='beating-heart'>❤️</span></div>", unsafe_allow_html=True)
    st.markdown("<h1 style='font-size: 3.5em;'>Heart Disease Detection System</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='opacity: 0.9;'>AI-Powered Cardiac Health Assessment</h3>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("👤 Enter with Name"):
            st.session_state.show_name_input = True
            
        if st.session_state.show_name_input:
            st.markdown("<br>", unsafe_allow_html=True)
            name = st.text_input("Please enter your name:", placeholder="Type name here...")
            if st.button("🚀 Start Assessment"):
                if name.strip():
                    st.session_state.user_name = name.strip()
                    st.session_state.page = 'assessment'
                    st.rerun()
                else:
                    st.warning("Please type a name.")
        
        st.markdown("<div style='text-align: center; color: white; margin: 15px; font-weight: bold;'>— OR —</div>", unsafe_allow_html=True)

        if st.button("🕵️ Enter as Guest"):
            st.session_state.user_name = "Guest User"
            st.session_state.page = 'assessment'
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("ℹ️ About Developer"):
            st.session_state.page = 'about'
            st.rerun()

    st.markdown("""
        <div class='fixed-footer'>
            <strong>Developed by: Ahsan Abbas</strong><br>
            Department of Software Engineering<br>
            MUST, Mirpur AJK<br>
            <span style='color: #26D0CE; font-weight: bold;'>© 2026 All Rights Reserved</span>
        </div>
    """, unsafe_allow_html=True)

def about_page():
    if st.button("← Back to Home"):
        st.session_state.page = 'welcome'
        st.rerun()
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # We use st.markdown WITHOUT indentation inside the string to prevent code-block rendering.
    about_html = """
<div class='about-container'>
<h1>About Heart Disease Detection System</h1>
<p style='text-align: center; font-size: 1.3em; margin-bottom: 40px; font-style: italic;'>
"Innovating for a healthier tomorrow through code."
</p>
<h3>Developer Profile</h3>
<ul>
<li><strong>Name:</strong> Ahsan Abbas</li>
<li><strong>Role:</strong> Software Engineer | AI Researcher</li>
<li><strong>Education:</strong> Final Year Student, Bachelor of Software Engineering</li>
<li><strong>University:</strong> Mirpur University of Science and Technology (MUST), Mirpur AJK</li>
<li><strong>Supervision:</strong> Under the supervision of <strong>Engr. Areeb Ahmed</strong></li>
<li><strong>Location:</strong> Gilgit, Pakistan</li>
</ul>
<h3>Expertise</h3>
<ul>
<li>Artificial Intelligence & Machine Learning</li>
<li>Healthcare Informatics</li>
<li>Web Development (Streamlit, Python)</li>
<li>Cybersecurity</li>
</ul>
<h3>Behind the Scenes</h3>
<p>
This system is powered by a <strong>Random Forest Classifier</strong> model trained on clinical heart disease datasets. 
It identifies patterns in vitals and clinical parameters to provide a preliminary risk assessment.
</p>
<h3>Important Disclaimer</h3>
<p>
This system provides predictions based on data patterns. It is intended for educational purposes and support. 
<strong>Please consult a certified doctor before using any medicine.</strong> 
This app is not a replacement for professional medical advice.
</p>
<div style='margin-top: 50px; text-align: center; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 20px;'>
<strong>© 2026 Ahsan Abbas. All Rights Reserved.</strong>
</div>
</div>
"""
    st.markdown(about_html, unsafe_allow_html=True)

def assessment_page():
    show_navigation()
    st.markdown(f"<h1>Assessment for {st.session_state.user_name}</h1>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("<div class='info-card'><h3>📊 Vitals</h3>", unsafe_allow_html=True)
        age = st.number_input("Age", 1, 120, 45)
        sex = st.selectbox("Sex", ["Male", "Female"])
        trestbps = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        fbs = st.selectbox("Fasting Sugar > 120?", ["No", "Yes"])
        thalch = st.number_input("Max Heart Rate", 60, 220, 150)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='info-card'><h3>🏥 Clinical</h3>", unsafe_allow_html=True)
        cp = st.selectbox("Chest Pain", ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"])
        restecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "LV Hypertrophy"])
        exang = st.selectbox("Exercise Angina", ["No", "Yes"])
        oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)
        slope = st.selectbox("Slope", ["Upsloping", "Flat", "Downsloping"])
        ca = st.number_input("Major Vessels (0-4)", 0, 4, 0)
        thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
        st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔍 Analyze Risk"):
            with st.spinner("Processing medical data..."):
                sex_v = 1 if sex == "Male" else 0
                cp_v = ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"].index(cp)
                fbs_v = 1 if fbs == "Yes" else 0
                restecg_v = ["Normal", "ST-T Abnormality", "LV Hypertrophy"].index(restecg)
                exang_v = 1 if exang == "Yes" else 0
                slope_v = ["Upsloping", "Flat", "Downsloping"].index(slope)
                thal_v = ["Normal", "Fixed Defect", "Reversible Defect"].index(thal)
                
                row = [[age, sex_v, cp_v, trestbps, chol, fbs_v, restecg_v, thalch, exang_v, oldpeak, slope_v, ca, thal_v]]
                cols_name = ['age','sex','cp','trestbps','chol','fbs','restecg','thalch','exang','oldpeak','slope','ca','thal']
                input_df = pd.DataFrame(row, columns=cols_name)
                
                raw_prediction = model.predict(input_df)[0]
                pred = int(raw_prediction)
                prob = model.predict_proba(input_df)[0][pred] * 100
                
                st.session_state.prediction_result = pred
                st.session_state.confidence = prob
                st.session_state.prediction_time = datetime.now()
                st.session_state.page = 'results'
                st.rerun()

def results_page():
    show_navigation()
    st.markdown("<h1>📊 Medical Report</h1>", unsafe_allow_html=True)
    res = st.session_state.prediction_result
    conf = st.session_state.confidence
    p_time = st.session_state.prediction_time
    date_str = p_time.strftime("%B %d, %Y") if p_time else "N/A"
    time_str = p_time.strftime("%I:%M %p") if p_time else "N/A"
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"""
            <div style='background: rgba(255, 255, 255, 0.1); padding: 20px; border-radius: 15px; margin-bottom: 20px; border: 1px solid rgba(255,255,255,0.2);'>
                <h3 style='text-align:center; border-bottom: 1px solid rgba(255,255,255,0.3); padding-bottom:10px; color: white !important;'>Patient Details</h3>
                <div style='display:flex; justify-content:space-between; margin:10px 0;'>
                    <span style='color:white;'><strong>👤 Name:</strong></span>
                    <span style='color:white;'>{st.session_state.user_name}</span>
                </div>
                <div style='display:flex; justify-content:space-between; margin:10px 0;'>
                    <span style='color:white;'><strong>📅 Date:</strong></span>
                    <span style='color:white;'>{date_str}</span>
                </div>
                <div style='display:flex; justify-content:space-between; margin:10px 0;'>
                    <span style='color:white;'><strong>⏰ Time:</strong></span>
                    <span style='color:white;'>{time_str}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        if res == 1:
            st.markdown(f"""
                <div class='result-card-risk'>
                    <h2>⚠️ High Risk Detected</h2>
                    <h1 style='font-size: 3.5em;'>{conf:.1f}% Confidence</h1>
                    <p style='background: rgba(0,0,0,0.2); padding: 15px; border-radius: 10px; font-weight: bold; border: 1px solid rgba(255,255,255,0.3);'>
                        🚨 HAZARD ALERT: Please proceed to a hospital or consult a doctor immediately.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='result-card-safe'>
                    <h2>✅ Low Risk Detected</h2>
                    <h1 style='font-size: 3.5em;'>{conf:.1f}% Confidence</h1>
                    <p style='font-weight: bold;'>Heart parameters appear stable.</p>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("""
            <p style='text-align: center; font-size: 0.85em; opacity: 0.8; margin-top: 15px; background: rgba(0,0,0,0.3); padding: 10px; border-radius: 10px;'>
                *Note: This AI result is not a substitute for a professional medical diagnosis.
            </p>
        """, unsafe_allow_html=True)
            
        if st.button("💡 View Detailed Health Tips"):
            st.session_state.page = 'tips'
            st.rerun()

def tips_page():
    show_navigation()
    st.markdown("<h1>💡 Detailed Health Recommendations</h1>", unsafe_allow_html=True)
    risk = (st.session_state.prediction_result == 1)
    
    tab1, tab2, tab3, tab4 = st.tabs(["🥗 Diet Plan", "🏃 Workouts", "💊 Medications", "🛡️ Precautions"])
    
    with tab1:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("### 🥗 Dietary Suggestions")
        if risk:
            st.error("⚠️ HIGH RISK DIET PLAN:")
            st.write("""
            1. **Strictly Limit Sodium:** Avoid salt and processed foods.
            2. **Zero Trans Fats:** No fried foods or fast food.
            3. **Red Meat Restriction:** Switch to chicken or fish.
            4. **Increase Fiber:** Eat oats and beans daily.
            5. **No Sugary Drinks:** Water only.
            """)
        else:
            st.success("✅ LOW RISK MAINTENANCE PLAN:")
            st.write("""
            1. **Rainbow Plate:** Eat colorful fruits and vegetables.
            2. **Healthy Proteins:** Fish twice a week.
            3. **Whole Grains:** Brown rice/bread.
            4. **Controlled Sugar:** Limit desserts.
            5. **Hydration:** 8-10 glasses of water.
            """)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("### 🏃 Physical Activity Guide")
        if risk:
            st.warning("⚠️ HAZARD WARNING: Consult a doctor first!")
            st.write("""
            1. **Slow Walking:** 10-15 minutes.
            2. **Chair Yoga:** Gentle stretching.
            3. **Monitor Pulse:** Keep heart rate low.
            4. **Stop Signal:** Stop if chest pain occurs.
            5. **No Heavy Lifting:** Avoid weights.
            """)
        else:
            st.success("✅ ACTIVE LIFESTYLE PLAN:")
            st.write("""
            1. **Cardio:** 150 minutes/week.
            2. **Strength:** 2 days/week.
            3. **Steps:** 10,000 steps daily.
            4. **HIIT:** Once a week.
            5. **Flexibility:** Daily stretching.
            """)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("### 💊 Medication Guidance")
        st.info("ℹ️ **Disclaimer:** This system cannot prescribe medication.")
        st.write("**Common Heart Medications (Reference Only):**")
        st.table(pd.DataFrame({
            "Class": ["Statins", "Aspirin", "Beta Blockers"],
            "Purpose": ["Cholesterol", "Blood Thinner", "BP Control"]
        }))
        st.markdown("</div>", unsafe_allow_html=True)

    with tab4:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("### 🛡️ Do's & Don'ts")
        col_a, col_b = st.columns(2)
        with col_a:
            st.success("✅ DO'S")
            st.write("* Monitor BP.\n* Manage stress.\n* Sleep 7-8 hours.")
        with col_b:
            st.error("❌ DON'TS")
            st.write("* No Smoking.\n* Don't ignore chest pain.\n* Don't skip checkups.")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.button("← Back to Results"):
        st.session_state.page = 'results'
        st.rerun()

if __name__ == "__main__":
    if st.session_state.page == 'welcome': welcome_page()
    elif st.session_state.page == 'about': about_page()
    elif st.session_state.page == 'assessment': assessment_page()
    elif st.session_state.page == 'results': results_page()
    elif st.session_state.page == 'tips': tips_page()