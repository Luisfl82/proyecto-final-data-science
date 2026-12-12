"""ETAPA 3 - PERSISTENCIA: guarda los features en SQLite usando SQLAlchemy 2.0."""
import logging

import polars as pl
from sqlalchemy import (Column, Date, Float, Integer, MetaData, String, Table,
                        create_engine, delete, func, insert, select)

from config import settings

log = logging.getLogger(__name__)

metadata = MetaData()

# Definición de la tabla de destino (DDL en código)
clima_features = Table(
    "clima_features", metadata,
    Column("fecha", Date, primary_key=True),
    Column("temp_max", Float, nullable=False),
    Column("temp_min", Float, nullable=False),
    Column("lluvia_mm", Float, nullable=False),
    Column("viento_max", Float, nullable=False),
    Column("amplitud_termica", Float, nullable=False),
    Column("lluvia_ayer", Float, nullable=False),
    Column("temp_max_prom_3d", Float, nullable=False),
    Column("viento_prom_3d", Float, nullable=False),
    Column("lluvia_acum_7d", Float, nullable=False),
    Column("estacion", String(12), nullable=False),
    Column("llueve_manana", Integer, nullable=False),
)


def get_engine():
    return create_engine(settings.DB_URL)


def guardar():
    """Carga los features en la base. Es repetible: limpia la tabla antes de insertar (sin duplicados)."""
    columnas = [c.name for c in clima_features.columns]
    registros = pl.read_parquet(settings.FEATURES_PARQUET).select(columnas).to_dicts()
    engine = get_engine()
    metadata.create_all(engine)                       # CREATE TABLE IF NOT EXISTS
    with engine.begin() as conn:                      # transacción: o se guarda todo o nada
        conn.execute(delete(clima_features))
        conn.execute(insert(clima_features), registros)
        total = conn.execute(select(func.count()).select_from(clima_features)).scalar_one()
    log.info("SQLAlchemy: %s filas guardadas en la tabla clima_features", total)
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    guardar()
