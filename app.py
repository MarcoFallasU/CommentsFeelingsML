"""
app.py — Punto de entrada de la interfaz.
Uso: streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title='Sentiment Analyzer',
    page_icon='🌙',
    layout='centered'
)

from ui import mostrar_ui

mostrar_ui()