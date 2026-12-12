"""ETAPA 2 - PROCESAMIENTO: Polars (limpieza/normalización) + DuckDB (features con SQL de ventanas)."""
import json
import logging

import duckdb
import polars as pl

from config import settings

log = logging.getLogger(__name__)

COLUMNAS_NUMERICAS = ["temp_max", "temp_min", "lluvia_mm", "viento_max"]


def normalizar_con_polars():
    """Lee el JSON crudo, normaliza nombres y tipos, trata nulos y duplicados. Guarda Parquet limpio."""
    crudo = json.loads(settings.RAW_FILE.read_text(encoding="utf-8"))["daily"]
    df = pl.DataFrame({
        "fecha": crudo["time"],
        "temp_max": crudo["temperature_2m_max"],
        "temp_min": crudo["temperature_2m_min"],
        "lluvia_mm": crudo["precipitation_sum"],
        "viento_max": crudo["wind_speed_10m_max"],
    })
    n_inicial = df.height
    df = (
        df.with_columns(pl.col("fecha").str.to_date("%Y-%m-%d"))
        .with_columns(pl.col(COLUMNAS_NUMERICAS).cast(pl.Float64))
        .unique(subset="fecha", keep="first", maintain_order=True)          # sin fechas duplicadas
        .sort("fecha")
        .with_columns(pl.col(COLUMNAS_NUMERICAS).fill_null(strategy="forward"))  # nulos: se repite el último valor
        .drop_nulls(subset=COLUMNAS_NUMERICAS)                               # nulos al inicio que no se pueden rellenar
        .with_columns((pl.col("temp_max") - pl.col("temp_min")).alias("amplitud_termica"))
    )
    log.info("Polars: %s filas de entrada -> %s filas limpias", n_inicial, df.height)
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(settings.CLEAN_PARQUET)
    return settings.CLEAN_PARQUET


def generar_features_con_duckdb():
    """Usa DuckDB para crear features con funciones de ventana y la variable objetivo llueve_manana."""
    origen = settings.CLEAN_PARQUET.as_posix()
    destino = settings.FEATURES_PARQUET.as_posix()
    consulta = f"""
        WITH base AS (
            SELECT
                fecha, temp_max, temp_min, lluvia_mm, viento_max, amplitud_termica,
                LAG(lluvia_mm) OVER (ORDER BY fecha)                                  AS lluvia_ayer,
                AVG(temp_max)  OVER (ORDER BY fecha ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS temp_max_prom_3d,
                AVG(viento_max) OVER (ORDER BY fecha ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS viento_prom_3d,
                SUM(lluvia_mm) OVER (ORDER BY fecha ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS lluvia_acum_7d,
                LEAD(lluvia_mm) OVER (ORDER BY fecha)                                 AS lluvia_manana,
                CASE WHEN month(fecha) IN (12, 1, 2) THEN 'verano'
                     WHEN month(fecha) IN (3, 4, 5)  THEN 'otonio'
                     WHEN month(fecha) IN (6, 7, 8)  THEN 'invierno'
                     ELSE 'primavera' END                                             AS estacion
            FROM read_parquet('{origen}')
        )
        SELECT
            fecha, temp_max, temp_min, lluvia_mm, viento_max, amplitud_termica,
            lluvia_ayer, temp_max_prom_3d, viento_prom_3d, lluvia_acum_7d, estacion,
            CASE WHEN lluvia_manana > {settings.UMBRAL_LLUVIA_MM} THEN 1 ELSE 0 END   AS llueve_manana
        FROM base
        WHERE lluvia_ayer IS NOT NULL AND lluvia_manana IS NOT NULL   -- se descartan los bordes sin ventana completa
        ORDER BY fecha
    """
    con = duckdb.connect(database=":memory:")      # motor embebido, no crea archivos de base de datos
    con.execute(f"COPY ({consulta}) TO '{destino}' (FORMAT PARQUET)")
    filas = con.execute(f"SELECT COUNT(*) FROM read_parquet('{destino}')").fetchone()[0]
    con.close()
    log.info("DuckDB: %s filas de features guardadas en %s", filas, settings.FEATURES_PARQUET.relative_to(settings.BASE_DIR))
    return settings.FEATURES_PARQUET


def procesar():
    normalizar_con_polars()
    return generar_features_con_duckdb()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    procesar()
