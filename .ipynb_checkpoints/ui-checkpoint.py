# ui.py — Sentiment Analyzer UI

import streamlit as st
from transformers import pipeline as hf_pipeline
from src.preprocessing import download_nltk_resources, limpiar_texto
from src.models import cargar_modelo

CONFIG = {
    'positivo': {'label': 'Positive', 'emoji': '😊', 'color': '#20dad8'},
    'negativo': {'label': 'Negative', 'emoji': '😠', 'color': '#e05c5c'},
    'neutral':  {'label': 'Neutral',  'emoji': '😐', 'color': '#1d9fbb'},
}

@st.cache_resource
def cargar_recursos():
    download_nltk_resources()
    modelo  = cargar_modelo('lr_model')
    gpt2    = hf_pipeline("text-generation", model="gpt2",                max_new_tokens=20)
    opt350  = hf_pipeline("text-generation", model="facebook/opt-350m",   max_new_tokens=20)
    return modelo, gpt2, opt350

def extraer_palabras_clave(texto_limpio, sentimiento, modelo, top_n=5):
    STOPWORDS = {
        'the','a','an','and','or','but','in','on','at','to','for',
        'of','with','by','from','is','was','are','were','be','been',
        'have','has','had','do','does','did','will','would','could',
        'should','may','might','it','its','this','that','these','those',
        'i','my','me','we','our','you','your','he','she','they','their',
        'am','not','no','so','as','if','up','out','about','into','than',
        'then','them','him','her','what','which','who','how','when','where'
    }
    vectorizer = modelo[0]
    classifier = modelo[-1]
    vocab      = vectorizer.get_feature_names_out()
    clases     = list(classifier.classes_)
    if sentimiento not in clases:
        return []
    coefs = classifier.coef_[clases.index(sentimiento)]
    vec   = vectorizer.transform([texto_limpio]).toarray()[0]
    puntuaciones = [
        (vocab[i], coefs[i])
        for i in range(len(vocab))
        if vec[i] > 0 and vocab[i] not in STOPWORDS and len(vocab[i]) > 2
    ]
    puntuaciones.sort(key=lambda x: x[1], reverse=True)
    return [p[0] for p in puntuaciones[:top_n]]

def generar_explicacion(sentimiento, palabras_clave, gpt2, opt350):
    import re
    etiqueta          = {'positivo': 'positive', 'negativo': 'negative', 'neutral': 'neutral'}.get(sentimiento, sentimiento)
    keywords_str      = ", ".join(palabras_clave[:3]) if palabras_clave else "the words used"

    prompt = (
        f"The comment contains words like {keywords_str}. "
        f"This makes it {etiqueta} because"
    )

    def completar(generador):
        resultado  = generador(prompt, do_sample=False, max_new_tokens=20, repetition_penalty=1.5)[0]["generated_text"]
        completado = resultado[len(prompt):].strip()
        completado = re.sub(r'[^a-zA-Z\s]', '', completado).strip()
        completado = " ".join(completado.split()[:12])
        if not completado.endswith('.'):
            completado += '.'
        return completado

    resp_gpt2  = completar(gpt2)
    resp_opt   = completar(opt350)

    return resp_gpt2, resp_opt


def aplicar_estilos():
    st.markdown("""
    <style>
        .stApp { background-color: #12151f; }

        .header-card {
            background: #123a49;
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.5rem;
            border: 1px solid #12667f;
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .header-icon {
            background: #12667f;
            border-radius: 10px;
            width: 44px;
            height: 44px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            flex-shrink: 0;
        }
        .header-title {
            font-size: 16px;
            font-weight: 600;
            color: #20dad8;
            margin: 0 0 2px;
        }
        .header-sub {
            font-size: 12px;
            color: #1d9fbb;
            margin: 0;
        }

        .meta-label {
            font-size: 10px;
            color: #12667f;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 6px;
        }

        .result-card {
            background: #123a49;
            border-radius: 14px;
            border: 1px solid #12667f;
            padding: 1.5rem;
            margin-top: 1rem;
        }

        .kw-tag {
            display: inline-block;
            background: #12151f;
            border: 1px solid #12667f;
            border-radius: 999px;
            padding: 4px 14px;
            font-size: 12px;
            color: #20dad8;
            margin: 3px;
            font-weight: 500;
        }

        .gpt-box {
            background: #12151f;
            border-radius: 10px;
            border: 1px solid #12667f;
            padding: 1rem 1.25rem;
            margin-top: 1rem;
            font-size: 13px;
            color: #1d9fbb;
            line-height: 1.7;
        }

        .bar-track {
            background: #12151f;
            border-radius: 999px;
            height: 7px;
            overflow: hidden;
            margin-bottom: 10px;
        }

        .bar-fill {
            height: 7px;
            border-radius: 999px;
        }

        .divider {
            height: 1px;
            background: #12667f;
            margin: 1rem 0;
            opacity: 0.4;
        }

        .stTextArea textarea {
            background: #123a49 !important;
            color: #20dad8 !important;
            border: 1px solid #12667f !important;
            border-radius: 10px !important;
            font-size: 14px !important;
        }
        .stTextArea textarea::placeholder { color: #12667f !important; }
        .stTextArea textarea:focus {
            border-color: #1d9fbb !important;
            box-shadow: 0 0 0 2px rgba(29,159,187,0.2) !important;
        }

        .stButton > button {
            border-radius: 10px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            padding: 0.55rem 1rem !important;
            transition: all 0.2s !important;
        }
        .stButton > button[kind="primary"] {
            background: #12667f !important;
            color: #20dad8 !important;
            border: 1px solid #1d9fbb !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: #1d9fbb !important;
            color: #12151f !important;
        }
        .stButton > button[kind="secondary"] {
            background: #123a49 !important;
            color: #1d9fbb !important;
            border: 1px solid #12667f !important;
        }
        .stButton > button[kind="secondary"]:hover {
            background: #12667f !important;
            color: #20dad8 !important;
        }

        .footer {
            text-align: center;
            font-size: 11px;
            color: #12667f;
            margin-top: 2rem;
            padding-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)


def mostrar_ui():
    aplicar_estilos()

    # Header
    st.markdown("""
    <div class="header-card">
        <div class="header-icon">🌊</div>
        <div>
            <p class="header-title">Sentiment Analyzer</p>
            <p class="header-sub">Detects whether a comment is positive, negative or neutral</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Carga modelos
    with st.spinner("Loading models..."):
        modelo, gpt2, opt350 = cargar_recursos()

    # Input
    if 'comentario' not in st.session_state:
        st.session_state.comentario = ''
    if 'input_key' not in st.session_state:
        st.session_state.input_key = 0

    comentario = st.text_area(
        "Comment",
        value=st.session_state.comentario,
        placeholder="E.g: This movie was absolutely amazing...",
        height=110,
        key=f"comentario_{st.session_state.input_key}"  
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        analizar = st.button("✨ Analyze sentiment", type="primary", use_container_width=True)
    with col2:
        limpiar = st.button("🗑️ Clear", type="secondary", use_container_width=True)

    if limpiar:
        st.session_state.comentario = ''
        st.session_state.input_key += 1  # ← fuerza a Streamlit a recrear el widget
        st.rerun()

    if analizar and comentario.strip():
        with st.spinner("Analyzing..."):
            texto_limpio   = limpiar_texto(comentario)
            prediccion     = modelo.predict([texto_limpio])[0]
            probabilidades = modelo.predict_proba([texto_limpio])[0]
            confianza      = max(probabilidades) * 100
            palabras_clave = extraer_palabras_clave(texto_limpio, prediccion, modelo)
            explicacion_gpt2, explicacion_opt = generar_explicacion(prediccion, palabras_clave, gpt2, opt350)

        c = CONFIG.get(prediccion, {'label': prediccion, 'emoji': '🔍', 'color': '#20dad8'})

        # Resultado
        st.markdown(f"""
        <div class="result-card">
            <div style="display:flex;align-items:center;gap:16px;margin-bottom:1rem;">
                <div style="font-size:3rem;line-height:1;">{c['emoji']}</div>
                <div>
                    <p class="meta-label">Detected sentiment</p>
                    <p style="font-size:28px;font-weight:700;color:{c['color']};margin:0 0 2px;">
                        {c['label']}</p>
                    <p style="font-size:13px;color:#1d9fbb;margin:0;">
                        {confianza:.1f}% confidence</p>
                </div>
            </div>
            <p style="font-size:13px;color:#1d9fbb;font-style:italic;
                      background:#12151f;border-radius:8px;padding:10px 14px;margin:0;">
                "{comentario[:100]}{'...' if len(comentario) > 100 else ''}"
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Barras de confianza
        st.markdown("<p class='meta-label' style='margin-top:1.25rem;'>Model confidence</p>",
                    unsafe_allow_html=True)
        for clase, prob in sorted(zip(modelo.classes_, probabilidades),
                                  key=lambda x: x[1], reverse=True):
            color_barra = CONFIG.get(clase, {}).get('color', '#20dad8')
            st.markdown(f"""
            <div style="margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;
                            font-size:12px;color:#1d9fbb;margin-bottom:4px;">
                    <span>{clase}</span>
                    <span style="font-weight:600;">{prob*100:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width:{prob*100:.1f}%;background:{color_barra};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Palabras clave
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown("<p class='meta-label'>Key words</p>", unsafe_allow_html=True)
        kw_html = " ".join([f'<span class="kw-tag">{kw}</span>' for kw in palabras_clave])
        st.markdown(kw_html, unsafe_allow_html=True)

        # Explicaciones
        st.markdown(f"""
        <div class="gpt-box">
            <p class="meta-label" style="margin-bottom:6px;">🤖 GPT-2</p>
            This comment is <strong style="color:{c['color']};">{c['label'].lower()}</strong>
            because {explicacion_gpt2}
        </div>
        <div class="gpt-box" style="margin-top:8px;">
            <p class="meta-label" style="margin-bottom:6px;">⚡ OPT-350M</p>
            This comment is <strong style="color:{c['color']};">{c['label'].lower()}</strong>
            because {explicacion_opt}
        </div>
        """, unsafe_allow_html=True)

    elif analizar and not comentario.strip():
        st.warning("Please enter a comment before analyzing.")