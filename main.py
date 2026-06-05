"""
main.py — Punto de entrada del proyecto emotion-classifier.

Uso:
    python main.py --train     Entrena y guarda ambos modelos
    python main.py --evaluate  Carga modelos ya guardados y evalúa
    python main.py --predict "I love this so much!"
"""

import argparse
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score

from src.preprocessing import download_nltk_resources, limpiar_texto
from src.features import etiquetar_dataset
from src.models import (
    construir_pipeline_lr, construir_pipeline_svm,
    entrenar, guardar_modelo, cargar_modelo
)
from src.evaluate import (
    calcular_metricas, reporte_completo,
    guardar_matriz_confusion, guardar_comparacion_modelos
)
from src.predict import predecir

DATA_URL = 'https://huggingface.co/datasets/mrm8488/goemotions/resolve/main/goemotions.csv'


def cargar_datos() -> pd.DataFrame:
    print('Cargando dataset GoEmotions...')
    df = pd.read_csv(DATA_URL)
    print(f'Dataset cargado: {df.shape[0]:,} filas, {df.shape[1]} columnas')
    return df


def train():
    download_nltk_resources()

    df = cargar_datos()
    df = etiquetar_dataset(df)
    df['text_clean'] = df['text'].apply(limpiar_texto)

    print('\nDistribución de sentimientos:')
    print(df['sentimiento'].value_counts())

    X = df['text_clean']
    y = df['sentimiento']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f'\nEntrenamiento: {len(X_train):,} | Prueba: {len(X_test):,}')

    # --- Logistic Regression ---
    print('\nEntrenando Logistic Regression...')
    pipeline_lr = construir_pipeline_lr()
    pipeline_lr = entrenar(pipeline_lr, X_train, y_train)
    guardar_modelo(pipeline_lr, 'lr_model')

    y_pred_lr = pipeline_lr.predict(X_test)
    metricas_lr = calcular_metricas(y_test, y_pred_lr)
    reporte_completo('Logistic Regression', y_test, y_pred_lr)
    guardar_matriz_confusion(pipeline_lr[-1], y_test, y_pred_lr,
                             'Logistic Regression', cmap='Blues')

    # --- SVM ---
    print('\nEntrenando SVM (LinearSVC)...')
    pipeline_svm = construir_pipeline_svm()
    pipeline_svm = entrenar(pipeline_svm, X_train, y_train)
    guardar_modelo(pipeline_svm, 'svm_model')

    y_pred_svm = pipeline_svm.predict(X_test)
    metricas_svm = calcular_metricas(y_test, y_pred_svm)
    reporte_completo('SVM (LinearSVC)', y_test, y_pred_svm)
    guardar_matriz_confusion(pipeline_svm[-1], y_test, y_pred_svm,
                             'SVM', cmap='Oranges')

    # --- Comparación ---
    guardar_comparacion_modelos({
        'Logistic Regression': metricas_lr,
        'SVM (LinearSVC)':     metricas_svm,
    })

    mejor = 'Logistic Regression' if metricas_lr['f1'] >= metricas_svm['f1'] else 'SVM (LinearSVC)'
    print(f'\nMejor modelo según F1-Score: {mejor}')

    # --- Validación cruzada (solo LR como modelo final) ---
    print('\nEjecutando validación cruzada (5 folds) — Logistic Regression...')
    scores = cross_val_score(construir_pipeline_lr(), df['text_clean'],
                             df['sentimiento'], cv=5, scoring='f1_weighted', n_jobs=-1)
    print(f'F1 por fold: {scores.round(4)}')
    print(f'Promedio:    {scores.mean():.4f} ± {scores.std():.4f}')


def evaluate():
    """Carga los modelos ya guardados y vuelve a evaluarlos."""
    download_nltk_resources()
    df = cargar_datos()
    df = etiquetar_dataset(df)
    df['text_clean'] = df['text'].apply(limpiar_texto)

    _, X_test, _, y_test = train_test_split(
        df['text_clean'], df['sentimiento'],
        test_size=0.2, random_state=42, stratify=df['sentimiento']
    )

    for nombre in ['lr_model', 'svm_model']:
        modelo = cargar_modelo(nombre)
        y_pred = modelo.predict(X_test)
        reporte_completo(nombre, y_test, y_pred)


def predict_texto(texto: str):
    modelo = cargar_modelo('lr_model')
    resultado = predecir(texto, modelo=modelo)
    print(f'\nTexto:      {texto}')
    print(f'Predicción: {resultado["prediccion"].upper()}')
    if resultado['probabilidades']:
        print('Probabilidades:')
        for clase, prob in sorted(resultado['probabilidades'].items(),
                                  key=lambda x: x[1], reverse=True):
            barra = '█' * int(prob * 30)
            print(f'  {clase:<12} {prob:.4f}  {barra}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Emotion Classifier')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',    action='store_true', help='Entrena y guarda los modelos')
    group.add_argument('--evaluate', action='store_true', help='Evalúa los modelos guardados')
    group.add_argument('--predict',  type=str, metavar='TEXTO', help='Clasifica un texto')
    args = parser.parse_args()

    if args.train:
        train()
    elif args.evaluate:
        evaluate()
    elif args.predict:
        predict_texto(args.predict)