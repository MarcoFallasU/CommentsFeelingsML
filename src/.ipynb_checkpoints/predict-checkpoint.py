from src.preprocessing import limpiar_texto
from src.models import cargar_modelo


def predecir(texto: str, modelo=None) -> dict:
    """
    Clasifica un texto y retorna la predicción con probabilidades.

    Args:
        texto:  Texto crudo a clasificar.
        modelo: Pipeline ya cargado. Si es None, lo carga desde disco.

    Returns:
        dict con keys: prediccion, probabilidades, texto_limpio
    """
    if modelo is None:
        modelo = cargar_modelo('lr_model')

    texto_limpio = limpiar_texto(texto)
    prediccion   = modelo.predict([texto_limpio])[0]

    probabilidades = {}
    if hasattr(modelo, 'predict_proba'):
        probs = modelo.predict_proba([texto_limpio])[0]
        probabilidades = {
            clase: round(float(prob), 4)
            for clase, prob in zip(modelo.classes_, probs)
        }

    return {
        'prediccion':    prediccion,
        'probabilidades': probabilidades,
        'texto_limpio':  texto_limpio,
    }