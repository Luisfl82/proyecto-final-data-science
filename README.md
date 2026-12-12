# Pipeline de Ciencia de Datos: del dato a la predicción (clima -> Machine Learning)

Repositorio integrador que recorre **toda la cadena de un proyecto de datos**: consume una API pública, procesa los datos con herramientas de alto rendimiento, los guarda en una base de datos y entrena un modelo de Machine Learning que **lee directamente de esa base**.

**Stack:** Python 3.12 · Polars · DuckDB · SQLAlchemy 2.0 · Scikit-Learn

## 1. Qué problema resuelve
**Predecir si mañana va a llover** (clasificación binaria: `llueve_manana` = 1 si la precipitación del día siguiente supera 1 mm) usando el clima de hoy y de los últimos días. Es un caso simple y reproducible para demostrar el flujo completo, desde la ingesta hasta la evaluación del modelo.

## 2. Arquitectura del pipeline

```
  API Open-Meteo        Polars              DuckDB (SQL)           SQLAlchemy 2.0        Scikit-Learn
 (clima diario)  ──►  limpieza y tipos ──► features con ventanas ──►  SQLite (BD)  ──►  Pipeline + GridSearchCV
  src/ingesta.py     src/procesamiento.py  src/procesamiento.py   src/persistencia.py     src/modelo.py
```

La salida de la ingesta alimenta al procesamiento, este guarda los datos en la base de datos y el modelo de ML consume esos datos desde la base para generar la predicción final.

| Etapa | Herramienta | Archivo |
|---|---|---|
| Ingesta desde API (llaves en `.env`, manejo de errores) | `requests`, `python-dotenv` | `src/ingesta.py` |
| Normalización y limpieza | **Polars** | `src/procesamiento.py` |
| Features con SQL de ventanas (LAG, LEAD, AVG/SUM OVER) | **DuckDB** | `src/procesamiento.py` |
| Persistencia en base de datos | **SQLAlchemy 2.0** + SQLite | `src/persistencia.py` |
| Entrenamiento, `GridSearchCV` y métricas | **Scikit-Learn** (`Pipeline`, `ColumnTransformer`) | `src/modelo.py` |
| Orquestación del flujo | `argparse` | `main.py` |

## 3. Estructura del repositorio
```
.
├── main.py                    # Ejecuta el flujo completo o un solo paso
├── requirements.txt           # Dependencias
├── .env.example               # Plantilla de variables de entorno (copiar a .env)
├── .gitignore
├── verificar_entrega.py       # Comprueba automáticamente los criterios de la consigna
├── config/
│   └── settings.py            # Lee el .env y define rutas RELATIVAS al proyecto
├── src/
│   ├── ingesta.py             # Etapa 1: API -> JSON crudo
│   ├── procesamiento.py       # Etapa 2: Polars + DuckDB -> Parquet
│   ├── persistencia.py        # Etapa 3: SQLAlchemy -> SQLite
│   └── modelo.py              # Etapa 4: lee la BD, GridSearchCV, métricas
├── scripts/
│   └── generar_muestra_offline.py   # Genera datos de muestra (plan B sin internet)
├── data/raw/                  # JSON crudo y muestra offline
├── docs/arquitectura.md       # Decisiones de diseño
└── reports/                   # Métricas finales y matriz de confusión
```

## 4. Instalación
Requisito: **Python 3.12** (funciona también con 3.10 o superior).

1. **Clonar el repositorio** y entrar a la carpeta:
   ```bash
   git clone https://github.com/Luisfl82/proyecto-final-data-science.git
   cd proyecto-final-data-science
   ```
2. **Crear y activar el entorno virtual:**
   - Windows: `python -m venv .venv` y luego `.venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv .venv` y luego `source .venv/bin/activate`
3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Crear el archivo de configuración** a partir de la plantilla:
   - Windows: `copy .env.example .env`
   - Mac/Linux: `cp .env.example .env`

   Los valores por defecto funcionan sin tocar nada: la API es gratuita y no necesita clave. Si en el futuro se usara una API con clave, se escribe en `.env` (nunca en el código), y el archivo `.env` está en `.gitignore`.

## 5. Uso
**Todo el flujo con un comando:**
```bash
python main.py
```
**Cada parte por separado**, en este orden (equivale a `ingesta -> procesamiento -> base de datos -> train`):
```bash
python main.py --paso ingesta          # 1) API -> data/raw/clima_raw.json
python main.py --paso procesamiento    # 2) Polars + DuckDB -> data/processed/*.parquet
python main.py --paso persistencia     # 3) SQLAlchemy -> data/clima.db
python main.py --paso modelo           # 4) ML (lee la BD) -> models/ y reports/
```
Opciones útiles:
- `python main.py --reset` borra la base de datos y los archivos generados antes de ejecutar (validación desde cero).
- `python main.py --sin-fallback` falla si la API no responde, en lugar de usar los datos de muestra.

**Plan B sin internet:** si la API no responde, la ingesta usa `data/raw/clima_muestra_offline.json` (datos simulados con la misma estructura que la API) y lo avisa con un `WARNING`.

**Salidas que genera el flujo:** `data/clima.db` (base de datos), `models/modelo_lluvia.joblib` (modelo), `reports/metricas_finales.json` y `reports/matriz_confusion.png`.

## 6. Resultados del modelo
Esta tabla se **actualiza automáticamente** con las métricas reales cada vez que se ejecuta el flujo (también quedan en `reports/metricas_finales.json`). Evaluación sobre el 20% más reciente de los datos.

<!-- METRICAS:INICIO -->
| Métrica | Valor |
|---|---|
| Mejor modelo | LogisticRegression (C=1) |
| Accuracy | 0.671 |
| Precision | 0.347 |
| Recall | 0.531 |
| F1 (test) | 0.419 |
| ROC-AUC | 0.688 |
| F1 en validación cruzada | 0.437 |
| F1 en train | 0.493 |
| Brecha F1 train - test | 0.074 (sin overfitting evidente) |

Filas de entrenamiento: 875 | Filas de prueba: 219.
<!-- METRICAS:FIN -->

![Matriz de confusión](reports/matriz_confusion.png)

Predecir lluvia con pocas variables diarias es un problema difícil, por eso el desempeño es moderado. El objetivo es demostrar el pipeline completo y una evaluación honesta.

## 7. Decisiones técnicas
- **Split temporal, no aleatorio:** son datos de una serie de tiempo; mezclar días al azar filtraría información del futuro. Se entrena con el 80% más antiguo y se evalúa con el 20% más reciente.
- **`GridSearchCV` con `TimeSeriesSplit`:** compara Regresión Logística y Random Forest optimizando F1 (la clase "llueve" es minoritaria).
- **Control de overfitting:** se compara el F1 de entrenamiento con el de prueba y se avisa si la brecha supera 0.10.
- **`class_weight="balanced"`** para no ignorar la clase minoritaria.
- **Persistencia repetible:** la tabla se crea si no existe y se limpia antes de cargar; ejecutar varias veces no duplica datos. La carga usa una transacción (o se guarda todo, o nada).
- **Portabilidad:** rutas relativas con `pathlib`, configuración en `.env` y ninguna credencial escrita en el código.

## 8. Validación final (desde cero)
1. Borrar la base y lo generado: `python main.py --reset --paso ingesta`
2. Ejecutar `python main.py` y verificar que termine con `Listo.`
3. Confirmar que existen `data/clima.db`, `models/modelo_lluvia.joblib`, `reports/metricas_finales.json` y `reports/matriz_confusion.png`.
4. Ejecutar `python verificar_entrega.py` para comprobar los criterios de la consigna.

## 9. Criterios de evaluación y dónde se cumplen
| Criterio | Evidencia |
|---|---|
| **Completitud:** ingesta, ETL, base de datos y ML | `src/ingesta.py`, `src/procesamiento.py`, `src/persistencia.py`, `src/modelo.py` y `main.py` que los une |
| **Calidad técnica:** manejo de errores y código legible | `try/except` y `raise_for_status()` en la ingesta, plan B offline, transacción en la base, funciones cortas con docstrings |
| **Portabilidad:** `requirements.txt` y `.env.example` | Ambos en la raíz; rutas relativas en `config/settings.py` |
| **Métricas de ML:** bien evaluado y sin overfitting evidente | `GridSearchCV` + `TimeSeriesSplit`, métricas en la sección 6 y brecha train-test en `reports/metricas_finales.json` |

## 10. Verificación automática
`verificar_entrega.py` comprueba por código que el repositorio cumple la consigna (estructura, uso de Polars, DuckDB, SQLAlchemy y GridSearchCV, ausencia de rutas absolutas y de credenciales, README y `.env.example` completos, métricas sin overfitting). No necesita instalar nada:
```bash
python verificar_entrega.py
```

## 11. Fuente de los datos
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api): temperatura máxima y mínima, precipitación y viento máximo diarios. Coordenadas por defecto: La Plata, Buenos Aires (2022-2024).
