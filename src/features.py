import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Emociones agrupadas por sentimiento (dataset GoEmotions)
EMOCIONES_POSITIVAS = [
    'admiration', 'amusement', 'approval', 'caring',
    'curiosity', 'desire', 'excitement', 'gratitude',
    'joy', 'love', 'optimism', 'pride', 'relief'
]

EMOCIONES_NEGATIVAS = [
    'anger', 'annoyance', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'fear', 'grief',
    'nervousness', 'remorse', 'sadness'
]

EMOCIONES_NEUTRALES = ['confusion', 'realization', 'surprise', 'neutral']


def clasificar_sentimiento(fila: pd.Series) -> str:
    """Asigna positivo/negativo/neutral a una fila del dataset GoEmotions."""
    puntaje_pos = fila[EMOCIONES_POSITIVAS].sum()
    puntaje_neg = fila[EMOCIONES_NEGATIVAS].sum()
    if puntaje_pos > puntaje_neg:
        return 'positivo'
    elif puntaje_neg > puntaje_pos:
        return 'negativo'
    return 'neutral'


def etiquetar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Añade la columna 'sentimiento' al DataFrame."""
    df = df.copy()
    df['sentimiento'] = df.apply(clasificar_sentimiento, axis=1)
    return df


def construir_vectorizer_bow(max_features: int = 5000) -> CountVectorizer:
    """Crea un CountVectorizer (Bag of Words)."""
    return CountVectorizer(max_features=max_features)


def construir_vectorizer_tfidf(
    max_features: int = 5000,
    ngram_range: tuple = (1, 2)
) -> TfidfVectorizer:
    """Crea un TfidfVectorizer con los parámetros usados en el proyecto."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words='english'
    )


def extraer_palabras_clave(texto: str, vectorizer: CountVectorizer, top_n: int = 5):
    """Retorna las palabras con mayor peso en el vector del texto dado."""
    vec = vectorizer.transform([texto])
    arr = vec.toarray()[0]
    indices = arr.argsort()[::-1]
    vocab = vectorizer.get_feature_names_out()
    palabras = []
    for i in indices:
        if arr[i] > 0:
            palabras.append((vocab[i], round(float(arr[i]), 4)))
        if len(palabras) >= top_n:
            break
    return palabras