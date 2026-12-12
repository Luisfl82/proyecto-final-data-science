"""ETAPA 4 - MACHINE LEARNING: lee la base de datos, optimiza hiperparámetros con GridSearchCV y exporta métricas."""
import json
import logging

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")   # permite guardar gráficos sin abrir ventanas
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import settings

log = logging.getLogger(__name__)

TARGET = "llueve_manana"
COLS_NUM = ["temp_max", "temp_min", "lluvia_mm", "viento_max", "amplitud_termica",
            "lluvia_ayer", "temp_max_prom_3d", "viento_prom_3d", "lluvia_acum_7d"]
COLS_CAT = ["estacion"]


def cargar_desde_db():
    """El modelo lee los datos DIRECTAMENTE de la base de datos creada en la etapa de persistencia."""
    from sqlalchemy import select
    from src.persistencia import clima_features, get_engine
    with get_engine().connect() as conn:
        df = pd.read_sql(select(clima_features).order_by(clima_features.c.fecha), conn)
    df.columns = [str(c) for c in df.columns]      # nombres de columna como texto normal (str)
    log.info("Datos leídos de la base: %s filas", len(df))
    return df


def construir_pipeline():
    preprocesador = ColumnTransformer([
        ("num", Pipeline([("imputador", SimpleImputer(strategy="median")), ("escalador", StandardScaler())]), COLS_NUM),
        ("cat", Pipeline([("imputador", SimpleImputer(strategy="most_frequent")),
                          ("codificador", OneHotEncoder(handle_unknown="ignore"))]), COLS_CAT),
    ])
    return Pipeline([("prep", preprocesador), ("clf", LogisticRegression())])


def entrenar(df):
    """Split temporal 80/20, GridSearchCV (TimeSeriesSplit) y evaluación. Devuelve (modelo, métricas, y_test, y_pred)."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]      # scikit-learn necesita nombres de columna tipo str
    df = df.sort_values("fecha").reset_index(drop=True)
    X = df[COLS_NUM + COLS_CAT].copy()
    X[COLS_NUM] = X[COLS_NUM].astype(float)         # numéricas como float
    X[COLS_CAT] = X[COLS_CAT].astype(object)        # categóricas como texto
    y = df[TARGET].astype(int)
    corte = int(len(df) * 0.8)                        # los datos son una serie de tiempo: no se mezclan al azar
    X_train, X_test, y_train, y_test = X.iloc[:corte], X.iloc[corte:], y.iloc[:corte], y.iloc[corte:]

    grilla = [
        {"clf": [LogisticRegression(max_iter=1000, class_weight="balanced", random_state=settings.RANDOM_STATE)],
         "clf__C": [0.01, 0.1, 1, 10]},
        {"clf": [RandomForestClassifier(class_weight="balanced", random_state=settings.RANDOM_STATE, n_jobs=-1)],
         "clf__n_estimators": [100, 200], "clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [5, 20]},
    ]
    busqueda = GridSearchCV(construir_pipeline(), grilla, cv=TimeSeriesSplit(n_splits=4), scoring="f1",
                            n_jobs=-1, refit=True)
    busqueda.fit(X_train, y_train)
    modelo = busqueda.best_estimator_

    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]
    f1_train = f1_score(y_train, modelo.predict(X_train))
    f1_test = f1_score(y_test, y_pred)
    metricas = {
        "mejor_modelo": type(modelo.named_steps["clf"]).__name__,
        "mejores_hiperparametros": {k: v for k, v in busqueda.best_params_.items() if k != "clf"},
        "filas_train": int(len(X_train)), "filas_test": int(len(X_test)),
        "f1_validacion_cruzada": round(float(busqueda.best_score_), 4),
        "f1_train": round(float(f1_train), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_test), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "brecha_f1_train_test": round(float(f1_train - f1_test), 4),
    }
    metricas["posible_overfitting"] = bool(metricas["brecha_f1_train_test"] > 0.10)
    return modelo, metricas, y_test, y_pred


def exportar(modelo, metricas, y_test, y_pred):
    settings.MODELS_DIR.mkdir(exist_ok=True)
    settings.REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(modelo, settings.MODELS_DIR / "modelo_lluvia.joblib")
    (settings.REPORTS_DIR / "metricas_finales.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in pd.DataFrame(cm).stack().items():
        ax.text(j, i, int(v), ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No llueve", "Llueve"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No llueve", "Llueve"])
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title("Matriz de confusión (test)")
    fig.tight_layout(); fig.savefig(settings.REPORTS_DIR / "matriz_confusion.png", dpi=120); plt.close(fig)


MARCA_INICIO = "<!-- METRICAS:INICIO -->"
MARCA_FIN = "<!-- METRICAS:FIN -->"


def actualizar_readme(metricas):
    """Escribe en el README la tabla de resultados REAL de esta ejecución (entre las marcas del archivo)."""
    ruta = settings.BASE_DIR / "README.md"
    if not ruta.exists():
        return
    texto = ruta.read_text(encoding="utf-8")
    if MARCA_INICIO not in texto or MARCA_FIN not in texto:
        return
    hiper = ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in metricas["mejores_hiperparametros"].items())
    veredicto = "posible overfitting" if metricas["posible_overfitting"] else "sin overfitting evidente"
    tabla = f"""{MARCA_INICIO}
| Métrica | Valor |
|---|---|
| Mejor modelo | {metricas['mejor_modelo']} ({hiper}) |
| Accuracy | {metricas['accuracy']:.3f} |
| Precision | {metricas['precision']:.3f} |
| Recall | {metricas['recall']:.3f} |
| F1 (test) | {metricas['f1']:.3f} |
| ROC-AUC | {metricas['roc_auc']:.3f} |
| F1 en validación cruzada | {metricas['f1_validacion_cruzada']:.3f} |
| F1 en train | {metricas['f1_train']:.3f} |
| Brecha F1 train - test | {metricas['brecha_f1_train_test']:.3f} ({veredicto}) |

Filas de entrenamiento: {metricas['filas_train']} | Filas de prueba: {metricas['filas_test']}.
{MARCA_FIN}"""
    antes = texto.split(MARCA_INICIO)[0]
    despues = texto.split(MARCA_FIN)[1]
    ruta.write_text(antes + tabla + despues, encoding="utf-8")


def main():
    df = cargar_desde_db()
    modelo, metricas, y_test, y_pred = entrenar(df)
    exportar(modelo, metricas, y_test, y_pred)
    actualizar_readme(metricas)
    log.info("Métricas finales: %s", json.dumps(metricas, ensure_ascii=False))
    if metricas["posible_overfitting"]:
        log.warning("La brecha de F1 entre train y test supera 0.10: revisar posible overfitting.")
    return metricas


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    main()
