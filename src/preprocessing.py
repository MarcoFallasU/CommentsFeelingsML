import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

def download_nltk_resources():
    """Descarga los recursos de NLTK necesarios."""
    resources = ['punkt', 'wordnet', 'stopwords',
                 'averaged_perceptron_tagger', 'punkt_tab',
                 'averaged_perceptron_tagger_eng']
    for r in resources:
        nltk.download(r, quiet=True)

def limpiar_texto(texto: str) -> str:
    """Elimina HTML, URLs, caracteres especiales y convierte a minúsculas."""
    texto = str(texto)
    texto = re.sub(r'<.*?>', '', texto)
    texto = re.sub(r'http\S+|www\S+', '', texto)
    texto = re.sub(r'[^a-zA-Z0-9\s]', '', texto)
    texto = texto.lower()
    return texto.strip()

def _obtener_tipo_palabra(tag: str):
    """Convierte etiquetas POS de NLTK al formato que entiende WordNet."""
    if tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

def aplicar_lemmatizacion(texto: str) -> str:
    """Tokeniza y lematiza el texto usando contexto gramatical."""
    lemmatizer = WordNetLemmatizer()
    palabras = word_tokenize(texto.lower())
    palabras_con_tipo = nltk.pos_tag(palabras)
    palabras_lemma = [
        lemmatizer.lemmatize(palabra, _obtener_tipo_palabra(tag))
        for palabra, tag in palabras_con_tipo
        if palabra.isalpha()
    ]
    return ' '.join(palabras_lemma)

def preprocesar(texto: str) -> str:
    """Pipeline completo: limpieza + lemmatización."""
    return aplicar_lemmatizacion(limpiar_texto(texto))