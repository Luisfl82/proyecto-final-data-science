"""Configuración central. Lee variables de entorno (.env) y define rutas RELATIVAS al proyecto."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]      # raíz del proyecto (sin rutas absolutas)
load_dotenv(BASE_DIR / ".env")

# --- API ---
API_URL = os.getenv("API_URL") or "https://archive-api.open-meteo.com/v1/archive"
API_KEY = os.getenv("API_KEY", "")                  # opcional: esta API gratuita no la necesita
LATITUDE = float(os.getenv("LATITUDE") or -34.92)
LONGITUDE = float(os.getenv("LONGITUDE") or -57.95)
START_DATE = os.getenv("START_DATE") or "2022-01-01"
END_DATE = os.getenv("END_DATE") or "2024-12-31"
TIMEOUT = int(os.getenv("TIMEOUT_SEGUNDOS") or 30)

# --- Rutas ---
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RAW_FILE = RAW_DIR / "clima_raw.json"
SAMPLE_FILE = RAW_DIR / "clima_muestra_offline.json"
CLEAN_PARQUET = PROCESSED_DIR / "clima_limpio.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "clima_features.parquet"

# --- Base de datos ---
DB_URL = os.getenv("DB_URL") or f"sqlite:///{(BASE_DIR / 'data' / 'clima.db').as_posix()}"

# --- Modelo ---
RANDOM_STATE = 42
UMBRAL_LLUVIA_MM = 1.0       # se considera "llueve" si precipita más de 1 mm
