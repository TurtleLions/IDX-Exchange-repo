import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import math
import os

st.set_page_config(page_title="California Property Close Price Predictor", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
    }
    .stNumberInput label {
        font-weight: bold;
        color: #34495e;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏡 California Property Close Price Predictor")
st.write("Enter the property details below to predict the closing price using the champion ensemble model.")

@st.cache_resource
def load_assets():
    model_path = os.path.join('models', 'optuna_champion_ensemble.pkl')
    defaults_path = os.path.join('models', 'feature_defaults.json')
    
    model = joblib.load(model_path)
    with open(defaults_path, 'r') as f:
        defaults = json.load(f)
    return model, defaults

try:
    with st.spinner("Loading best model..."):
        model, defaults_dict = load_assets()
    feature_names = defaults_dict['features']
    medians = defaults_dict['medians']
except Exception as e:
    st.error(f"Failed to load model or defaults. Error: {e}")
    st.stop()

st.markdown("### 🔑 Basic Features")
col1, col2, col3, col4 = st.columns(4)

with col1:
    living_area = st.number_input("Living Area (sqft)", min_value=1.0, value=float(medians.get('LivingArea', 1500)), step=100.0)
with col2:
    beds = st.number_input("Bedrooms", min_value=0.0, value=float(medians.get('BedroomsTotal', 3)), step=1.0)
with col3:
    baths = st.number_input("Bathrooms", min_value=0.0, value=float(medians.get('BathroomsTotalInteger', 2)), step=1.0)
with col4:
    lot_size = st.number_input("Lot Size (sqft)", min_value=1.0, value=float(medians.get('LotSizeSquareFeet', 5000)), step=500.0)

# Prepare dictionary for all features
input_dict = medians.copy()

st.markdown("---")
st.markdown("### ⚙️ Advanced Features")
st.write("These features have been pre-filled with the median values from the training dataset. You can tweak them if you have more detailed information about the property.")

with st.expander("Show / Edit Advanced Features"):
    advanced_features = [f for f in feature_names if f not in ['LivingArea', 'BedroomsTotal', 'BathroomsTotalInteger', 'LotSizeSquareFeet']]
    
    cols = st.columns(4)
    for i, f in enumerate(advanced_features):
        col = cols[i % 4]
        val = medians[f]
        if isinstance(val, (int, float)):
            if math.isnan(val):
                val = 0.0
            
            # Format display based on typical values
            if val == int(val) and abs(val) < 1e5:
                input_dict[f] = col.number_input(f, value=float(val), format="%.0f")
            else:
                input_dict[f] = col.number_input(f, value=float(val), format="%.4f")
        else:
            input_dict[f] = col.text_input(f, value=str(val))

# Overwrite input dictionary with our basic features
input_dict['LivingArea'] = living_area
input_dict['BedroomsTotal'] = beds
input_dict['BathroomsTotalInteger'] = baths
input_dict['LotSizeSquareFeet'] = lot_size

# Dynamically recalculate engineered features that depend on our 4 basic inputs
if 'LivingArea_Sq' in input_dict:
    input_dict['LivingArea_Sq'] = living_area ** 2
if 'LivingArea_Cu' in input_dict:
    input_dict['LivingArea_Cu'] = living_area ** 3
if 'LotSize_Sq' in input_dict:
    input_dict['LotSize_Sq'] = lot_size ** 2
if 'BedBathRatio' in input_dict:
    input_dict['BedBathRatio'] = beds / baths if baths > 0 else beds

st.markdown("---")

# Predict Button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button("🚀 Predict Closing Price", type="primary", use_container_width=True)

if predict_btn:
    # Construct DataFrame in the exact order of feature_names
    input_df = pd.DataFrame([input_dict])[feature_names]
    
    try:
        # Predict
        y_pred_log = model.predict(input_df)
        prediction = np.expm1(y_pred_log)[0]
        
        st.success("### Prediction Successful!")
        st.markdown(f"<h1 style='text-align: center; color: #27ae60;'>${prediction:,.2f}</h1>", unsafe_allow_html=True)
        
        # Display summary of what was fed to the model
        with st.expander("View model input data"):
            st.dataframe(input_df)
            
    except Exception as e:
        st.error(f"Error making prediction: {e}")
