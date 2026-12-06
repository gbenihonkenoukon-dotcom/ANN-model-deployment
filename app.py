
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="ANN Strain Prediction",
    page_icon="📊",
    layout="centered"
)

# Application title
st.title("Soil Strain Prediction Using ANN")

st.write(
    "This application uses a trained Artificial Neural Network "
    "to predict soil strain from stress and void ratio."
)

st.divider()

# Load the saved ANN model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "ann_model.pkl"
    return joblib.load(model_path)

model = load_model()

st.subheader("Input soil parameters")

# Input fields
stress = st.text_input(
    "Stress",
    placeholder="Enter stress value"
)

void_ratio = st.text_input(
    "Void ratio",
    placeholder="Enter void ratio"
)

# Prediction button
if st.button("Predict Strain", type="primary"):

    try:
        stress_value = float(stress)
        void_ratio_value = float(void_ratio)

        if stress_value < 0 or void_ratio_value < 0:
            st.error("Please enter non-negative values.")

        else:
            # Prepare input data
            new_data = pd.DataFrame({
                "stress": [stress_value],
                "void ratio": [void_ratio_value]
            })

            # Make prediction
            prediction = model.predict(new_data)

            # Display prediction
            st.success("Prediction completed successfully!")

            st.metric(
                label="Predicted Strain",
                value=f"{prediction[0]:.6f}"
            )

            # Display input and output
            st.subheader("Prediction details")

            results = new_data.copy()
            results["Predicted strain"] = prediction

            st.dataframe(results, use_container_width=True)

    except ValueError:
        st.error("Please enter valid numerical values in both fields.")

st.divider()

st.caption(
    "ANN model developed for geotechnical strain prediction. "
    "Predictions should be interpreted within the range of the "
    "experimental data used to train the model."
)
