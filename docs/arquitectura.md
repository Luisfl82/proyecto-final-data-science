# Arquitectura y decisiones de diseño

## Flujo de datos
1. **Ingesta** (`src/ingesta.py`): pide a la API los datos diarios y guarda el JSON crudo en `data/raw/`. Maneja errores HTTP, caídas de conexión y timeouts; si la API no responde usa una muestra offline.
2. **Normalización** (`normalizar_con_polars`): convierte tipos (fecha, números), elimina fechas duplicadas, rellena nulos con el último valor conocido y calcula `amplitud_termica`. Resultado: `data/processed/clima_limpio.parquet`.
3. **Features** (`generar_features_con_duckdb`): una consulta SQL con funciones de ventana crea las variables predictoras (`lluvia_ayer`, promedios móviles de 3 días, lluvia acumulada de 7 días, estación) y el objetivo `llueve_manana`. Resultado: `data/processed/clima_features.parquet`.
4. **Persistencia** (`src/persistencia.py`): define la tabla `clima_features` con SQLAlchemy 2.0 y carga los datos en SQLite dentro de una transacción.
5. **Modelado** (`src/modelo.py`): lee de la base, entrena un `Pipeline` (`ColumnTransformer` + clasificador) con `GridSearchCV`, evalúa y exporta modelo y métricas.

## Por qué estas herramientas
- **Polars:** limpieza rápida y expresiva de datos tabulares.
- **DuckDB:** SQL analítico sobre archivos Parquet sin servidor de base de datos.
- **SQLAlchemy 2.0:** capa de persistencia independiente del motor (se puede cambiar SQLite por otra base cambiando `DB_URL`).
- **Scikit-Learn Pipeline:** el preprocesamiento viaja dentro del modelo y evita data leakage.

## Posibles mejoras
Más variables meteorológicas (humedad, presión), más años de datos, pruebas automáticas (`pytest`) y programación del flujo con un orquestador.
