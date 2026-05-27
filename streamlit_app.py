import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the trained Linear Regression model
@st.cache_resource
def load_model():
    with open('LinearRegressionModel.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

# Load the cleaned data to extract unique values for dropdowns
@st.cache_data
def load_data():
    return pd.read_csv('Cleaned_Car_data.csv')

car_data = load_data()

# App Title
st.title("🚗 Car Price Prediction App")
st.write("Enter the car details below to estimate its selling price.")

# Form UI for inputs
with st.form("prediction_form"):
    # Dropdowns populated dynamically from the dataset
    company = st.selectbox("Select Brand/Company", sorted(car_data['company'].unique()))
    
    # Filter car models based on selected company
    filtered_models = car_data[car_data['company'] == company]['name'].unique()
    car_model = st.selectbox("Select Car Model", sorted(filtered_models))
    
    year = st.selectbox("Year of Manufacture", sorted(car_data['year'].unique(), reverse=True))
    fuel_type = st.selectbox("Fuel Type", car_data['fuel_type'].unique())
    
    # Numeric input for KMS driven
    kms_driven = st.number_input("Distance Traveled (in KMS)", min_value=0, value=10000, step=500)
    
    # Submit button
    submit_button = st.form_submit_button(label="Predict Price")

# Handling Prediction
if submit_button:
    try:
        # Create a DataFrame matching the structure your model expects for prediction
        input_data = pd.DataFrame(
            [[car_model, company, year, kms_driven, fuel_type]],
            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
        )
        
        # Make prediction
        prediction = model.predict(input_data)
        
        # Display output
        estimated_price = np.round(prediction[0], 2)
        if estimated_price < 0:
            st.warning("The inputs provided returned an unrealistic valuation. Please check the features.")
        else:
            st.success(f"💰 Estimated Selling Price: ₹ {estimated_price:,.2f}")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")