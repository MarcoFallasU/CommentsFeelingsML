"""
app.py — Interfaz Streamlit para el emotion-classifier.

Uso:
    streamlit run app.py
"""

import streamlit as st
from src.preprocessing import limpiar_texto
from src.models import cargar_modelo
from src.predict import predecir

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title='Analizador de Sentimientos',
    page_icon='🔍',
    layout='centered'
)

# ── Carga del modelo (se cachea para no recargar en cada interacción) ────────
@st.cache_resource
def cargar():
    return cargar_modelo('lr_model')

# ── Paleta visual por sentimiento ────────────────────────────────────────────
CONFIG = {
    'positivo': {'emoji': '😊', 'color': '#2ecc71', 'label': 'Positivo'},
    'negativo': {'emoji': '😠', 'color': '#e74c3c', 'label': 'Negativo'},
    'neutral':  {'emoji': '😐', 'color': '#f39c12', 'label': 'Neutral'},
}

# ── UI ───────────────────────────────────────────────────────────────────────
st.title('🔍 Analizador de Sentimientos')
st.caption('Detecta si un comentario es **positivo**, **negativo** o **neutral** '
           'usando un modelo de Logistic Regression entrenado sobre GoEmotions.')

st.divider()

texto = st.text_area(
    'Escribe o pega un comentario en inglés:',
    placeholder='Ej: This movie was absolutely amazing, I loved every second of it!',
    height=120,
)

analizar = st.button('Analizar sentimiento', type='primary', use_container_width=True)

if analizar:
    if not texto.strip():
        st.warning('Por favor ingresá un texto antes de analizar.')
    else:
        try:
            modelo = cargar()
            resultado = predecir(texto, modelo=modelo)
            pred = resultado['prediccion']
            cfg  = CONFIG.get(pred, {'emoji': '❓', 'color': '#888', 'label': pred})

            st.divider()

            # Resultado principal
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(
                    f'<div style="font-size:64px;text-align:center">{cfg["emoji"]}</div>',
                    unsafe_allow_html=True
                )
            with col2:
                st.markdown(
                    f'<p style="font-size:28px;font-weight:600;color:{cfg["color"]};margin:0">'
                    f'{cfg["label"]}</p>',
                    unsafe_allow_html=True
                )
                st.caption(f'"{texto[:100]}{"..." if len(texto) > 100 else ""}"')

            # Probabilidades
            if resultado['probabilidades']:
                st.subheader('Confianza por clase')
                for clase, prob in sorted(resultado['probabilidades'].items(),
                                          key=lambda x: x[1], reverse=True):
                    c = CONFIG.get(clase, {})
                    etiqueta = f"{c.get('emoji','')  } {c.get('label', clase)}"
                    st.progress(prob, text=f'{etiqueta}  —  {prob*100:.1f}%')

            # Texto procesado
            with st.expander('Ver texto preprocesado'):
                st.code(resultado['texto_limpio'], language=None)

        except FileNotFoundError as e:
            st.error(str(e))
            st.info('Ejecutá primero: `python main.py --train`')

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption('Modelo: Logistic Regression · Dataset: GoEmotions (mrm8488/goemotions)')