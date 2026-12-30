
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Application heading
st.title("🏠 House Price Prediction")
st.write(
    "Estimate house prices using Machine Learning "
    "based on property characteristics."
)

st.divider()

st.subheader("Enter Property Details")

# Input form
with st.form("house_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        quality = st.slider(
            "Overall Quality",
            1, 10, 5
        )

        living_area = st.number_input(
            "Living Area (sq ft)",
            300, 6000, 1500
        )

        bedrooms = st.number_input(
            "Bedrooms",
            0, 8, 3
        )

    with col2:
        garage = st.number_input(
            "Garage Capacity (cars)",
            0, 5, 2
        )

        basement = st.number_input(
            "Basement Area (sq ft)",
            0, 3000, 800
        )

        first_floor = st.number_input(
            "First Floor Area (sq ft)",
            200, 3000, 1000
        )

    with col3:
        bathrooms = st.number_input(
            "Full Bathrooms",
            0, 5, 2
        )

        year_built = st.number_input(
            "Year Built",
            1872, 2010, 2000
        )

        lot_area = st.number_input(
            "Lot Area (sq ft)",
            500, 50000, 8000
        )

    submitted = st.form_submit_button(
        "Predict House Price",
        type="primary",
        use_container_width=True
    )


# Generate prediction
if submitted:

    # Create input DataFrame
    input_data = pd.DataFrame([{
        "OverallQual": quality,
        "GrLivArea": living_area,
        "GarageCars": garage,
        "TotalBsmtSF": basement,
        "1stFlrSF": first_floor,
        "FullBath": bathrooms,
        "YearBuilt": year_built,
        "LotArea": lot_area,
        "BedroomAbvGr": bedrooms
    }])

    # Predict price
    prediction = model.predict(input_data)[0]

    st.divider()

    st.success("Prediction generated successfully!")

    st.metric(
        label="Estimated House Price",
        value=f"${prediction:,.2f}"
    )

    st.caption(
        "This is an estimated selling price based on "
        "the trained model and historical housing data."
    )

    st.info(
        "The prediction is an estimate, not a guaranteed "
        "market value. The model was trained on housing "
        "data from Ames, Iowa, USA."
    )
