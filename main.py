"""Ejecuta el pipeline completo: ingesta -> procesamiento (Polars + DuckDB) -> base de datos (SQLAlchemy) -> ML.

Uso:
    python main.py                  # corre todo el flujo
    python main.py --paso ingesta   # corre un solo paso (ingesta | procesamiento | persistencia | modelo)
    python main.py --reset          # borra la base y los archivos generados antes de correr
    python main.py --sin-fallback   # falla si la API no responde (no usa datos de muestra)
"""
import argparse
import logging

from config import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
log = logging.getLogger("main")


def resetear():
    """Borra lo generado por el pipeline para poder verificar el flujo desde cero."""
    objetivos = [settings.BASE_DIR / "data" / "clima.db", settings.RAW_FILE,
                 settings.CLEAN_PARQUET, settings.FEATURES_PARQUET]
    for ruta in objetivos:
        if ruta.exists():
            ruta.unlink()
            log.info("Borrado: %s", ruta.relative_to(settings.BASE_DIR))


def main():
    parser = argparse.ArgumentParser(description="Pipeline de ciencia de datos: clima -> ML")
    parser.add_argument("--paso", choices=["ingesta", "procesamiento", "persistencia", "modelo", "todo"], default="todo")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--sin-fallback", action="store_true")
    args = parser.parse_args()

    if args.reset:
        resetear()
    if args.paso in ("ingesta", "todo"):
        from src.ingesta import ingestar
        ingestar(usar_fallback=not args.sin_fallback)
    if args.paso in ("procesamiento", "todo"):
        from src.procesamiento import procesar
        procesar()
    if args.paso in ("persistencia", "todo"):
        from src.persistencia import guardar
        guardar()
    if args.paso in ("modelo", "todo"):
        from src.modelo import main as entrenar_modelo
        entrenar_modelo()
    log.info("Listo.")


if __name__ == "__main__":
    main()
