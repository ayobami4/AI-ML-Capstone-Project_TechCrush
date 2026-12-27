import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Livestock Disease Prediction and Risk Assessment",
    page_icon="🐄",
    layout="centered"
)

st.title("Livestock Disease Prediction and Risk Assessment System")

st.write(
    "Enter the animal's information and observed symptoms "
    "to generate a machine-learning prediction."
)

st.info(
    "This application provides experimental machine-learning predictions "
    "and general guidance. It does not replace professional veterinary diagnosis."
)

st.warning(
    "The original dataset does not specify the units for Age or Body Temperature. "
    "The input ranges reflect the values observed in the dataset, "
    "not clinically validated limits."
)

# --------------------------------------------------
# 2. LOAD SAVED MACHINE-LEARNING MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    model_path = Path(__file__).resolve().parent / (
        "livestock_disease_prediction_models.pkl"
    )
    return joblib.load(model_path)

try:
    model_bundle = load_models()

    disease_model = model_bundle["disease_model"]
    severity_model = model_bundle["severity_model"]
    recommendation_model = model_bundle["recommendation_model"]

    disease_encoder = model_bundle["disease_encoder"]
    severity_encoder = model_bundle["severity_encoder"]
    recommendation_encoder = model_bundle["recommendation_encoder"]

except Exception as error:
    st.error(
        "The machine-learning models could not be loaded. "
        "Please check that the model file is in the project folder "
        "and that the required Python packages are installed."
    )
    st.exception(error)
    st.stop()

# --------------------------------------------------
# 3. INPUT CATEGORIES
# --------------------------------------------------

animals = ["buffalo", "cow", "goat", "sheep"]

symptoms = [
    "blisters on gums",
    "blisters on hooves",
    "blisters on mouth",
    "blisters on tongue",
    "chest discomfort",
    "chills",
    "crackling sound",
    "depression",
    "difficulty walking",
    "fatigue",
    "lameness",
    "loss of appetite",
    "painless lumps",
    "shortness of breath",
    "sores on gums",
    "sores on hooves",
    "sores on mouth",
    "sores on tongue",
    "swelling in abdomen",
    "swelling in extremities",
    "swelling in limb",
    "swelling in muscle",
    "swelling in neck",
    "sweats"
]

# --------------------------------------------------
# 4. FARMER INPUT FORM
# --------------------------------------------------

with st.form("prediction_form"):

    st.subheader("Animal Information")

    animal = st.selectbox(
        "Animal",
        animals,
        index=None,
        placeholder="Select animal",
        format_func=str.title
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=15,
        value=None,
        step=1,
        placeholder="Enter age (1–15)"
    )

    temperature = st.number_input(
        "Body Temperature",
        min_value=100.0,
        max_value=105.0,
        value=None,
        step=0.1,
        format="%.1f",
        placeholder="Enter body temperature (100–105)"
    )

    st.subheader("Observed Symptoms")

    symptom1 = st.selectbox(
        "Symptom 1",
        symptoms,
        index=None,
        placeholder="Select first symptom",
        format_func=str.title
    )

    symptom2 = st.selectbox(
        "Symptom 2",
        symptoms,
        index=None,
        placeholder="Select second symptom",
        format_func=str.title
    )

    symptom3 = st.selectbox(
        "Symptom 3",
        symptoms,
        index=None,
        placeholder="Select third symptom",
        format_func=str.title
    )

    submitted = st.form_submit_button(
        "Generate Prediction",
        use_container_width=True
    )

# --------------------------------------------------
# 5. VETERINARY SAFETY GUIDANCE
# --------------------------------------------------

disease_guidance = {
    "anthrax": (
        "Anthrax is a serious zoonotic disease. If anthrax is suspected, "
        "keep people and animals away from the affected animal or carcass. "
        "Do not slaughter, cut open, move, or consume the suspected animal "
        "or carcass. Contact veterinary authorities immediately."
    ),

    "blackleg": (
        "Blackleg can progress rapidly. Seek urgent veterinary attention. "
        "Avoid unnecessary movement of the affected animal and follow "
        "veterinary instructions."
    ),

    "foot and mouth": (
        "Foot and mouth disease is highly contagious. Isolate the affected "
        "animal where safe, restrict animal movement, and contact a "
        "veterinarian or relevant animal health authority promptly."
    ),

    "pneumonia": (
        "Arrange veterinary assessment. Provide a clean, well-ventilated "
        "environment, access to clean water, and minimise stress. "
        "Severe breathing difficulty requires immediate veterinary attention."
    ),

    "lumpy virus": (
        "The dataset's 'lumpy virus' category is associated with lumpy skin "
        "disease. Isolate the affected animal where possible, contact a "
        "veterinarian, and follow advice on vector control and biosecurity."
    )
}

severity_guidance = {
    "High Risk": (
        "High-risk assessment: seek immediate veterinary attention, "
        "particularly if the animal is collapsing, unable to stand, "
        "having difficulty breathing, or showing severe weakness."
    ),

    "Mid Risk": (
        "Medium-risk assessment: arrange veterinary assessment promptly, "
        "preferably on the same day. Monitor the animal closely."
    ),

    "Low Risk": (
        "Low-risk assessment: continue close monitoring and seek veterinary "
        "advice if symptoms persist or worsen."
    )
}

# --------------------------------------------------
# 6. VALIDATE INPUTS AND GENERATE PREDICTIONS
# --------------------------------------------------

if submitted:

    if (
        animal is None
        or age is None
        or temperature is None
        or symptom1 is None
        or symptom2 is None
        or symptom3 is None
    ):
        st.error("Please complete all the required fields.")

    elif len({symptom1, symptom2, symptom3}) != 3:
        st.error("Please select three different symptoms.")

    else:

        try:
            # ------------------------------------------
            # STAGE 1: DISEASE PREDICTION
            # ------------------------------------------

            disease_input = pd.DataFrame([{
                "Animal": animal,
                "Age": age,
                "Temperature": temperature,
                "Symptom 1": symptom1,
                "Symptom 2": symptom2,
                "Symptom 3": symptom3
            }])

            disease_encoded = disease_model.predict(disease_input)

            predicted_disease = disease_encoder.inverse_transform(
                disease_encoded.astype(int)
            )[0]

            disease_probabilities = disease_model.predict_proba(
                disease_input
            )

            disease_confidence = float(
                disease_probabilities.max()
            )

            # ------------------------------------------
            # STAGE 2: SEVERITY ASSESSMENT
            # ------------------------------------------

            severity_input = pd.DataFrame([{
                "Animal": animal,
                "Age": age,
                "Temperature": temperature,
                "Symptom 1": symptom1,
                "Symptom 2": symptom2,
                "Symptom 3": symptom3,
                "Predicted Disease": predicted_disease
            }])

            severity_encoded = severity_model.predict(
                severity_input
            )

            predicted_severity = severity_encoder.inverse_transform(
                severity_encoded.astype(int)
            )[0]

            # ------------------------------------------
            # STAGE 3: RECOMMENDATION PREDICTION
            # ------------------------------------------

            recommendation_input = pd.DataFrame([{
                "Symptom 1": symptom1,
                "Symptom 2": symptom2,
                "Symptom 3": symptom3,
                "Predicted Disease": predicted_disease,
                "Severity": predicted_severity
            }])

            recommendation_encoded = recommendation_model.predict(
                recommendation_input
            )

            predicted_recommendation = recommendation_encoder.inverse_transform(
                recommendation_encoded.astype(int)
            )[0]

            # ------------------------------------------
            # DISPLAY PREDICTION RESULTS
            # ------------------------------------------

            st.divider()
            st.header("Prediction Results")

            st.subheader("1. Suspected Disease")

            st.success(predicted_disease.title())

            st.metric(
                "Disease Model Confidence",
                f"{disease_confidence:.1%}"
            )

            st.caption(
                "This percentage represents the model's confidence in "
                "its predicted class. It is not the probability that "
                "the animal actually has the disease."
            )

            st.subheader("2. Severity Assessment")

            severity_display = {
                "High Risk": "High",
                "Mid Risk": "Medium",
                "Low Risk": "Low"
            }

            st.write(
                f"**Predicted Severity: "
                f"{severity_display[predicted_severity]}**"
            )

            st.subheader("3. Model-Generated Recommendation")

            st.write(predicted_recommendation)

            st.caption(
                "This recommendation is generated by the trained model "
                "and has not been independently validated as veterinary advice. "
                "Do not administer medicines or treatments based on this output "
                "without veterinary guidance."
            )

            # ------------------------------------------
            # VETERINARY SAFETY GUIDANCE
            # ------------------------------------------

            st.divider()
            st.header("Veterinary Safety Guidance")

            st.warning(
                disease_guidance.get(
                    predicted_disease,
                    "Contact a veterinarian for further assessment."
                )
            )

            st.info(
                severity_guidance[predicted_severity]
            )

            st.caption(
                "Serious warning signs require urgent veterinary attention "
                "regardless of the model's predicted severity. "
                "A model prediction must not delay professional assessment."
            )

        except Exception as error:
            st.error(
                "An error occurred while generating the predictions. "
                "Please check the model configuration and input data."
            )
            st.exception(error)