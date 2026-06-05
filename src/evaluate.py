import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

REPORTS_DIR = Path(__file__).parent.parent / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'


def calcular_metricas(y_true, y_pred) -> dict:
    """Retorna un dict con accuracy, precision, recall y f1 (weighted)."""
    return {
        'accuracy':  round(accuracy_score(y_true, y_pred), 4),
        'precision': round(precision_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'recall':    round(recall_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'f1':        round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
    }


def reporte_completo(modelo_nombre: str, y_true, y_pred, guardar: bool = True) -> dict:
    """Imprime y guarda (opcional) el classification_report como JSON."""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    print(f'\n=== {modelo_nombre.upper()} ===')
    print(classification_report(y_true, y_pred, zero_division=0))

    if guardar:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        ruta = REPORTS_DIR / f'metrics_{modelo_nombre}.json'
        with open(ruta, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Métricas guardadas en {ruta}')

    return report


def guardar_matriz_confusion(modelo, y_true, y_pred, nombre: str, cmap: str = 'Blues'):
    """Genera y guarda la imagen de la matriz de confusión."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=modelo.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=modelo.classes_)
    disp.plot(cmap=cmap)
    plt.title(f'Matriz de Confusión — {nombre}', fontsize=13)
    plt.tight_layout()
    ruta = FIGURES_DIR / f'confusion_matrix_{nombre.lower().replace(" ", "_")}.png'
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f'Matriz guardada en {ruta}')


def guardar_comparacion_modelos(resultados: dict):
    """Gráfico de barras comparando métricas entre modelos."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    nombres   = list(resultados.keys())
    metricas  = ['accuracy', 'precision', 'recall', 'f1']
    etiquetas = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x     = np.arange(len(etiquetas))
    ancho = 0.35
    colores = ['steelblue', 'darkorange']

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, (nombre, vals) in enumerate(resultados.items()):
        offset = ancho * (idx - (len(nombres) - 1) / 2)
        bars = ax.bar(x + offset, [vals[m] for m in metricas],
                      ancho, label=nombre, color=colores[idx], edgecolor='white')
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002,
                    f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas)
    ax.set_ylabel('Valor')
    ax.set_title('Comparación de Modelos', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    ruta = FIGURES_DIR / 'comparacion_modelos.png'
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f'Comparación guardada en {ruta}')