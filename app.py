import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page config
st.set_page_config(
    page_title="Prediksi Harga Mobil Bekas",
    page_icon="🚗",
    layout="wide"
)

# Load model dan data
@st.cache_resource
def load_models():
    with open('car_price_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('unique_values.pkl', 'rb') as f:
        unique_vals = pickle.load(f)
    return model, encoders, features, unique_vals

# Title
st.title("🚗 Prediksi Harga Mobil Bekas")
st.markdown("---")

# Load models
try:
    model, encoders, feature_columns, unique_values = load_models()
    
    # Sidebar untuk input
    st.sidebar.header("📝 Input Data Mobil")
    
    # Kategorikal inputs
    model_input = st.sidebar.selectbox(
        "Model Mobil",
        options=unique_values.get('model', ['Not Available'])
    )
    
    transmission_input = st.sidebar.selectbox(
        "Transmisi",
        options=unique_values.get('transmission', ['Manual', 'Automatic', 'Semi-Auto'])
    )
    
    fuel_type_input = st.sidebar.selectbox(
        "Tipe Bahan Bakar",
        options=unique_values.get('fuelType', ['Petrol', 'Diesel', 'Hybrid', 'Electric'])
    )
    
    st.sidebar.markdown("---")
    
    # Numerical inputs
    year_input = st.sidebar.number_input(
        "Tahun",
        min_value=1990,
        max_value=2024,
        value=2018,
        step=1
    )
    
    mileage_input = st.sidebar.number_input(
        "Jarak Tempuh (km)",
        min_value=0,
        max_value=500000,
        value=50000,
        step=1000
    )
    
    tax_input = st.sidebar.number_input(
        "Pajak Tahunan (£)",
        min_value=0,
        max_value=1000,
        value=150,
        step=10
    )
    
    mpg_input = st.sidebar.number_input(
        "MPG (Miles per Gallon)",
        min_value=0.0,
        max_value=200.0,
        value=50.0,
        step=0.1
    )
    
    engine_size_input = st.sidebar.number_input(
        "Ukuran Mesin (L)",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.1
    )
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Prediksi Harga", type="primary")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Informasi Mobil")
        
        info_data = {
            "Kategori": ["Model", "Tahun", "Transmisi", "Bahan Bakar", "Jarak Tempuh", "Pajak", "MPG", "Ukuran Mesin"],
            "Detail": [
                model_input,
                f"{year_input}",
                transmission_input,
                fuel_type_input,
                f"{mileage_input:,} km",
                f"£{tax_input}",
                f"{mpg_input} mpg",
                f"{engine_size_input}L"
            ]
        }
        
        df_info = pd.DataFrame(info_data)
        st.dataframe(df_info, use_container_width=True, hide_index=True)
    
    with col2:
        st.subheader("💰 Hasil Prediksi")
        
        if predict_button:
            # Prepare input data
            input_data = {}
            
            # Encode categorical
            if 'model' in encoders:
                try:
                    input_data['model_encoded'] = encoders['model'].transform([model_input])[0]
                except:
                    input_data['model_encoded'] = 0
                    
            if 'transmission' in encoders:
                try:
                    input_data['transmission_encoded'] = encoders['transmission'].transform([transmission_input])[0]
                except:
                    input_data['transmission_encoded'] = 0
                    
            if 'fuelType' in encoders:
                try:
                    input_data['fuelType_encoded'] = encoders['fuelType'].transform([fuel_type_input])[0]
                except:
                    input_data['fuelType_encoded'] = 0
            
            # Add numerical features
            input_data['year'] = year_input
            input_data['mileage'] = mileage_input
            input_data['tax'] = tax_input
            input_data['mpg'] = mpg_input
            input_data['engineSize'] = engine_size_input
            
            # Create DataFrame with correct feature order
            input_df = pd.DataFrame([input_data])
            input_df = input_df[feature_columns]
            
            # Predict
            prediction = model.predict(input_df)[0]
            
            # Display result
            st.metric(
                label="Estimasi Harga",
                value=f"£{prediction:,.0f}",
                delta=None
            )
            
            # Range prediksi
            st.info(f"**Range Harga:**\n\n£{prediction*0.9:,.0f} - £{prediction*1.1:,.0f}")
            
            st.success("✅ Prediksi berhasil!")
        else:
            st.info("👈 Silakan input data mobil di sidebar dan klik tombol Prediksi")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>📌 <b>Catatan:</b> Prediksi ini berdasarkan model machine learning Random Forest</p>
        <p>Akurasi prediksi dapat bervariasi tergantung kondisi pasar</p>
    </div>
    """, unsafe_allow_html=True)
    
except FileNotFoundError:
    st.error("""
    ❌ **Model belum tersedia!**
    
    Silakan jalankan file `train_model.py` terlebih dahulu untuk melatih model.
    
    Cara menjalankan:
    ```bash
    python train_model.py
    ```
    """)
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
    st.info("Pastikan semua file model tersedia dan format data sudah benar.")