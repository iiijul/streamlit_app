import streamlit as st

st.title("Aplikasi Pertamaku 🚀")
st.write("Halo! Aplikasi ini dibuat di Google Colab dan di-deploy lewat GitHub + Streamlit.")

nama = st.text_input("Masukkan nama kamu:")
if nama:
    st.success(f"Halo, {nama}! Deployment berhasil!")
