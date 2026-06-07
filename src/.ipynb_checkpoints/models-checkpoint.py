import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = Path(__file__).parent.parent / 'models'


def construir_pipeline_lr() -> object:
    """Pipeline completo: TF-IDF + Logistic Regression."""
    return make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english'),
        LogisticRegression(max_iter=1000, random_state=42)
    )


def construir_pipeline_svm() -> object:
    """Pipeline completo: TF-IDF + LinearSVC calibrado."""
    return make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english'),
        CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42))
    )


def entrenar(pipeline, X_train, y_train):
    """Entrena el pipeline y retorna el modelo ajustado."""
    pipeline.fit(X_train, y_train)
    return pipeline


def guardar_modelo(modelo, nombre: str):
    """Serializa el modelo en models/<nombre>.pkl"""
    MODELS_DIR.mkdir(exist_ok=True)
    ruta = MODELS_DIR / f'{nombre}.pkl'
    with open(ruta, 'wb') as f:
        pickle.dump(modelo, f)
    print(f'Modelo guardado en {ruta}')


def cargar_modelo(nombre: str):
    """Carga un modelo serializado desde models/<nombre>.pkl"""
    ruta = MODELS_DIR / f'{nombre}.pkl'
    if not ruta.exists():
        raise FileNotFoundError(
            f'No se encontró el modelo en {ruta}. '
            'Ejecuta primero: python main.py --train'
        )
    with open(ruta, 'rb') as f:
        return pickle.load(f)