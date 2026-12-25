import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

# --------------------------------------------------
# 2. Visual styling only
# --------------------------------------------------

st.markdown("""
<style>
<style>
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label,
    .stMarkdown, .stCaption, [data-testid="stCaptionContainer"] {
        color: #FFFFFF !important;
    }

    /* Inputs & selectboxes (including selected value text) */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        border-radius: 9px;
        border-color: #444444 !important;
        background-color: #222222 !important;
    }

    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    input, textarea {
        color: #FFFFFF !important;
    }

    /* Dropdown popover menu (rendered outside .stApp) */
    ul[data-baseweb="menu"] {
        background-color: #222222 !important;
    }
    ul[data-baseweb="menu"] li {
        color: #FFFFFF !important;
    }

    /* White alert boxes (info / success / warning) */
    [data-testid="stAlert"] {
        background-color: #FFFFFF !important;
        border-radius: 10px;
        border: 1px solid #DCE7EC !important;
    }

    [data-testid="stAlert"],
    [data-testid="stAlert"] * {
        color: #000000 !important;
        fill: #000000 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E1E9EF !important;
        border-radius: 12px;
        padding: 14px 16px;
    }

    [data-testid="stMetric"],
    [data-testid="stMetric"] * {
        color: #000000 !important;
    }

    /* Primary & secondary buttons */
    .stButton > button,
    .stButton > button[kind="primary"] {
        background: #176B70 !important;
        color: #FFFFFF !important;
        border: 0 !important;
        border-radius: 10px;
        min-height: 48px;
        font-weight: 650;
    }

    .stButton > button:hover,
    .stButton > button[kind="primary"]:hover {
        background: #12565A !important;
        color: #FFFFFF !important;
    }

    hr {
        border-color: #444444;
    }

    [data-testid="stSlider"] {
        padding-top: 0.25rem;
    }
 
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "optimized_svm.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# The following four features are not asked in the interface.
# Their values are the modes calculated from the supplied
# CDC training dataset (diabetes.csv).
EDUCATION_MODE = 6
INCOME_MODE = 8
ANY_HEALTHCARE_MODE = 1
NO_DOCTOR_COST_MODE = 0

# --------------------------------------------------
# 4. Application title
# --------------------------------------------------

st.title("Diabetes Risk Prediction System")

st.write(
    "Enter the health and lifestyle information "
    "below to obtain a preliminary model prediction."
)

st.info(
    "This research prototype uses the CDC Diabetes "
    "Health Indicators dataset."
)

# --------------------------------------------------
# 5. Patient Health Information
# --------------------------------------------------

st.header("Patient Health Information")
st.write("Please provide the following information.")

age_options = {
    1: "1–17 years",
    2: "18–24 years",
    3: "25–29 years",
    4: "30–34 years",
    5: "35–39 years",
    6: "40–44 years",
    7: "45–49 years",
    8: "50–54 years",
    9: "55–59 years",
    10: "60–64 years",
    11: "65–69 years",
    12: "70–74 years",
    13: "75–79 years",
    14: "80 years or older"
}

yes_no = {0: "No", 1: "Yes"}

col1, col2 = st.columns(2)

# --------------------------------------------------
# 5.1 Personal and Body Information
# --------------------------------------------------

with col1:

    st.subheader("Personal Information")

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    age = st.selectbox(
        "Age",
        list(age_options.keys()),
        format_func=lambda x: age_options[x]
    )

    st.subheader("Body Information")

    weight = st.number_input(
        "Weight (kg)",
        min_value=20.0,
        max_value=300.0,
        value=70.0,
        step=0.5
    )

    height = st.number_input(
        "Height (cm)",
        min_value=100.0,
        max_value=250.0,
        value=170.0,
        step=0.5
    )

    # Calculate BMI
    height_m = height / 100
    bmi = weight / (height_m ** 2)

    st.metric(
        "Calculated BMI",
        f"{bmi:.2f}"
    )

    # Display BMI category
    if bmi < 18.5:
        st.info("BMI Category: Underweight")
    elif bmi < 25:
        st.success("BMI Category: Normal weight")
    elif bmi < 30:
        st.warning("BMI Category: Overweight")
    else:
        st.warning("BMI Category: Obesity")

# --------------------------------------------------
# 5.2 Medical and Lifestyle Information
# --------------------------------------------------

with col2:

    st.subheader("Medical History")

    high_bp = st.selectbox(
        "Have you ever been told you have high blood pressure?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    high_chol = st.selectbox(
        "Have you ever been told you have high cholesterol?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    chol_check = st.selectbox(
        "Have you had your cholesterol checked within the last 5 years?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    stroke = st.selectbox(
        "Have you ever had a stroke?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    heart_disease = st.selectbox(
        "Have you ever had coronary heart disease or a heart attack?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    difficulty_walking = st.selectbox(
        "Do you have serious difficulty walking or climbing stairs?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    st.subheader("Lifestyle Information")

    smoker = st.selectbox(
    "Have you smoked at least 100 cigarettes (approximately 5 packs) in your lifetime?",
    [0, 1],
    format_func=lambda x: yes_no[x]
)

    physical_activity = st.selectbox(
        "Have you participated in physical activity during the past 30 days?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    fruits = st.selectbox(
        "Do you consume fruit at least once a day?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    veggies = st.selectbox(
        "Do you consume vegetables at least once a day?",
        [0, 1],
        format_func=lambda x: yes_no[x]
    )

    heavy_alcohol = st.selectbox(
    "Do you usually consume more than 14 alcoholic drinks per week (if male) or more than 7 drinks per week (if female)?",
    [0, 1],
    format_func=lambda x: yes_no[x]
)
    

# --------------------------------------------------
# 5.3 Recent Health Conditions
# --------------------------------------------------

st.subheader("Recent Health Conditions")

mental_health = st.slider(
    "During the past 30 days, how many days was your mental health not good?",
    0, 30, 0
)

physical_health = st.slider(
    "During the past 30 days, how many days was your physical health not good?",
    0, 30, 0
)

# --------------------------------------------------
# 5.4 Automatically Calculate General Health
# --------------------------------------------------

# Count selected health indicators
health_indicators = [
    int(bmi >= 30),
    high_bp,
    high_chol,
    stroke,
    heart_disease,
    difficulty_walking,
    smoker,
    int(physical_activity == 0)
]

indicator_count = sum(health_indicators)

# Assign General Health category
if indicator_count == 0:
    general_health = 1
    health_label = "Excellent"
elif indicator_count == 1:
    general_health = 2
    health_label = "Very Good"
elif indicator_count <= 3:
    general_health = 3
    health_label = "Good"
elif indicator_count <= 5:
    general_health = 4
    health_label = "Fair"
else:
    general_health = 5
    health_label = "Poor"

st.subheader("Automatically Estimated General Health")

st.metric(
    "General Health",
    health_label
)

st.caption(
    f"{indicator_count} out of 8 predefined health indicators "
    "were identified."
)

st.info(
    "General Health is estimated automatically using a "
    "research-defined rule. It is not a medical assessment."
)

# --------------------------------------------------
# 6. Prediction
# --------------------------------------------------

st.divider()

if st.button(
    "Predict Diabetes Risk",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "HighBP": high_bp,
        "HighChol": high_chol,
        "CholCheck": chol_check,
        "BMI": bmi,
        "Smoker": smoker,
        "Stroke": stroke,
        "HeartDiseaseorAttack": heart_disease,
        "PhysActivity": physical_activity,
        "Fruits": fruits,
        "Veggies": veggies,
        "HvyAlcoholConsump": heavy_alcohol,
        "AnyHealthcare": ANY_HEALTHCARE_MODE,
        "NoDocbcCost": NO_DOCTOR_COST_MODE,
        "GenHlth": general_health,
        "MentHlth": mental_health,
        "PhysHlth": physical_health,
        "DiffWalk": difficulty_walking,
        "Sex": sex,
        "Age": age,
        "Education": EDUCATION_MODE,
        "Income": INCOME_MODE
    }])

    # Match original training feature order
    input_data = input_data[model.feature_names_in_]

    # Calculate probability
    probability = model.predict_proba(input_data)[0][1]

    # Apply optimized threshold
    threshold = 0.127

    prediction = 1 if probability >= threshold else 0

    # Display results
    st.subheader("Prediction Result")

    st.metric(
        "Estimated probability of positive class",
        f"{probability * 100:.2f}%"
    )

    st.caption("Classification threshold: 12.7%")

    if prediction == 1:
        st.warning("Prediction: Diabetes / Prediabetes")
    else:
        st.success("Prediction: No Diabetes")

    st.progress(float(probability))

    st.caption(
        "The probability is a model estimate, not a clinically "
        "validated measure of an individual's likelihood of disease."
    )

    # --------------------------------------------------
    # 6.1 Personalized Health Recommendations
    # --------------------------------------------------

    st.divider()
    st.subheader("Personalized Health Recommendations")

    recommendations = []

    # Recommendations based on model prediction
    if prediction == 1:
        recommendations.append(
            "Arrange a medical assessment and discuss "
            "blood glucose testing, such as HbA1c or fasting blood glucose."
        )
    else:
        recommendations.append(
            "Continue regular health checkups. A negative model "
            "prediction does not rule out diabetes or prediabetes."
        )

    # Blood pressure
    if high_bp == 1:
        recommendations.append(
            "Monitor your blood pressure and discuss appropriate "
            "blood pressure management with a healthcare professional."
        )

    # Cholesterol
    if high_chol == 1:
        recommendations.append(
            "Discuss cholesterol management and appropriate "
            "follow-up testing with a healthcare professional."
        )

    # BMI
    if bmi >= 30:
        recommendations.append(
            "Consider gradual, sustainable weight-management goals "
            "with guidance from a qualified health professional."
        )
    elif bmi >= 25:
        recommendations.append(
            "Consider maintaining a balanced diet and healthy "
            "weight-management habits."
        )

    # Smoking
    if smoker == 1:
        recommendations.append(
            "Consider seeking support to stop smoking. "
            "Quitting can improve your overall health."
        )

    # Physical activity
    if physical_activity == 0:
        if difficulty_walking == 1:
            recommendations.append(
                "Discuss safe physical activity options with a "
                "healthcare professional, especially if movement is difficult."
            )
        else:
            recommendations.append(
                "Gradually introduce regular physical activity, "
                "starting with manageable activities such as walking."
            )

    # Diet
    if fruits == 0:
        recommendations.append(
            "Try to include fruit in your daily diet where available."
        )

    if veggies == 0:
        recommendations.append(
            "Try to include vegetables in your daily meals."
        )

    # Alcohol
    if heavy_alcohol == 1:
        recommendations.append(
            "Consider reducing alcohol consumption and discussing "
            "support options with a healthcare professional."
        )

    # Cholesterol screening
    if chol_check == 0:
        recommendations.append(
            "Consider discussing cholesterol screening with "
            "a healthcare professional."
        )

    # Display recommendations
    for i, recommendation in enumerate(recommendations, 1):
        st.markdown(f"**{i}.** {recommendation}")

    st.info(
        "These recommendations are general health guidance based "
        "on the information provided. They are not a diagnosis "
        "or a personalized medical treatment plan."
    )


# --------------------------------------------------
# 7. Disclaimer
# --------------------------------------------------

st.divider()

st.caption(
    
    "prototype. Predictions are not medical diagnoses and "
    "must not replace professional medical assessment or "
    "laboratory testing."
)
