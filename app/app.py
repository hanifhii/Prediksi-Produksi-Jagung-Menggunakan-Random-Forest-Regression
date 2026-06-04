import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('../model/rf_model.pkl')

st.title("Prediksi Produksi Jagung")
st.markdown("🔍 Berdasarkan Luas Panen dan Produktivitas")

# Input pengguna
luas_panen = st.number_input("Luas Panen (ha)", min_value=0.0)
produktivitas = st.number_input("Produktivitas (ku/ha)", min_value=0.0)

# Prediksi
if st.button("Prediksi Produksi"):
    data_input = pd.DataFrame([[luas_panen, produktivitas]], columns=['Luas Panen (ha)', 'Produktivitas (ku/ha)'])
    prediksi = model.predict(data_input)[0]
    st.success(f"📈 Prediksi Produksi Jagung: {prediksi:,.2f} ton")
