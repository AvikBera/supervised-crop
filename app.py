
import streamlit as st
import pandas as pd
import joblib
import os


# ============================================
# MODEL PATHS
# ============================================

MODEL_PATH = "models/random_forest_crop_yield_model.pkl"
ENCODER_PATH = "models/crop_yield_label_encoders.pkl"


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Crop Yield Prediction System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================
# LOAD MODEL AND ENCODERS
# ============================================

@st.cache_resource
def load_artifacts():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError(f"Encoders not found: {ENCODER_PATH}")

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODER_PATH)

    return model, encoders


try:
    model, encoders = load_artifacts()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")


# ============================================
# CUSTOM CSS
# ============================================

st.markdown("""
<style>

.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #2ecc71;
    text-align: center;
    margin-bottom: 1rem;
}

.sub-header {
    font-size: 1.2rem;
    color: #555;
    text-align: center;
    margin-bottom: 2rem;
}

.result-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 20px;
    text-align: center;
    margin: 1rem 0;
}

.crop-name {
    font-size: 2rem;
    font-weight: bold;
    color: white;
}

.confidence {
    font-size: 1.2rem;
    color: #f1c40f;
    margin-top: 0.5rem;
}

</style>
""", unsafe_allow_html=True)


# ============================================
# HEADER
# ============================================

st.markdown(
    '<div class="main-header">🌾 Crop Yield Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">AI-Powered Agricultural Decision Support System</div>',
    unsafe_allow_html=True
)


# ============================================
# MODEL STATUS
# ============================================

if model_loaded:
    st.success("✅ Random Forest Regression model loaded successfully")


# ============================================
# SIDEBAR
# ============================================

if model_loaded:

    with st.sidebar:

        st.markdown("## 📊 Input Parameters")
        st.markdown("---")

        st.markdown("### 🌱 Crop Information")

        crop = st.selectbox(
            "Select Crop",
            list(encoders["Crop"].classes_)
        )

        season = st.selectbox(
            "Select Season",
            list(encoders["Season"].classes_)
        )

        state = st.selectbox(
            "Select State",
            list(encoders["State"].classes_)
        )

        crop_year = st.number_input(
            "Crop Year",
            min_value=1900,
            max_value=2100,
            value=2020,
            step=1
        )

        st.markdown("---")

        st.markdown("### 🌧️ Land & Weather Conditions")

        area = st.number_input(
            "Area",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

        annual_rainfall = st.number_input(
            "Annual Rainfall",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

        st.markdown("---")

        st.markdown("### 🧪 Agricultural Inputs")

        fertilizer = st.number_input(
            "Fertilizer",
            min_value=0.0,
            value=10000.0,
            step=1000.0
        )

        pesticide = st.number_input(
            "Pesticide",
            min_value=0.0,
            value=100.0,
            step=10.0
        )


    # ============================================
    # PREDICTION FUNCTION
    # ============================================

    def predict_yield():

        crop_encoded = encoders["Crop"].transform([crop])[0]
        season_encoded = encoders["Season"].transform([season])[0]
        state_encoded = encoders["State"].transform([state])[0]

        input_data = pd.DataFrame(
            [[
                crop_encoded,
                crop_year,
                season_encoded,
                state_encoded,
                area,
                annual_rainfall,
                fertilizer,
                pesticide
            ]],
            columns=[
                "Crop",
                "Crop_Year",
                "Season",
                "State",
                "Area",
                "Annual_Rainfall",
                "Fertilizer",
                "Pesticide"
            ]
        )

        prediction = model.predict(input_data)[0]

        return prediction


    # ============================================
    # MAKE PREDICTION
    # ============================================

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        predict_button = st.button(
            "🔍 PREDICT CROP YIELD",
            use_container_width=True,
            type="primary"
        )


    if predict_button:

        with st.spinner("Analyzing agricultural conditions..."):

            try:

                predicted_yield = predict_yield()

                st.markdown("---")
                st.markdown("## 🌟 Prediction Result")

                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown(
                        """
                        <div style='font-size: 4rem; text-align: center;'>
                            🌾
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with col2:
                    st.markdown(
                        f"""
                        <div class="result-box">
                            <div class="crop-name">
                                {predicted_yield:,.4f}
                            </div>
                            <div class="confidence">
                                Predicted Crop Yield
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.success(
                    f"✅ Yield prediction generated for {crop} in {state}."
                )

            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")


# ============================================
# FOOTER
# ============================================

st.markdown("---")

st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🌾 Crop Yield Prediction System | Powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)
