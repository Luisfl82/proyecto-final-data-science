"""ETAPA 1 - INGESTA: consume la API Open-Meteo (datos meteorológicos diarios) y guarda el JSON crudo."""
import json
import logging
import sys

import requests

from config import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
log = logging.getLogger(__name__)

VARIABLES_DIARIAS = "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"


def descargar_api():
    """Pide los datos a la API. Devuelve un dict o None si falla (con mensajes claros)."""
    params = {
        "latitude": settings.LATITUDE,
        "longitude": settings.LONGITUDE,
        "start_date": settings.START_DATE,
        "end_date": settings.END_DATE,
        "daily": VARIABLES_DIARIAS,
        "timezone": "auto",
    }
    if settings.API_KEY:                       # la clave viene del .env, nunca escrita en el código
        params["apikey"] = settings.API_KEY
    try:
        respuesta = requests.get(settings.API_URL, params=params, timeout=settings.TIMEOUT)
        respuesta.raise_for_status()
        datos = respuesta.json()
        if "daily" not in datos:
            log.error("La respuesta de la API no trae el bloque 'daily': %s", str(datos)[:200])
            return None
        return datos
    except requests.exceptions.HTTPError as e:
        log.error("La API respondió con error HTTP: %s", e)
    except requests.exceptions.ConnectionError:
        log.error("Sin conexión con la API (internet caído o API caída).")
    except requests.exceptions.Timeout:
        log.error("La API tardó demasiado en responder.")
    except (requests.exceptions.RequestException, ValueError) as e:
        log.error("Falló la petición o la respuesta no es JSON válido: %s", e)
    return None


def cargar_muestra_offline():
    """Plan B: datos de muestra con la MISMA estructura que la API (se usa solo si la API no responde)."""
    if not settings.SAMPLE_FILE.exists():
        log.error("No existe %s. Ejecutá: python scripts/generar_muestra_offline.py", settings.SAMPLE_FILE)
        sys.exit(1)
    log.warning("Usando datos de MUESTRA OFFLINE (no son datos reales de la API).")
    return json.loads(settings.SAMPLE_FILE.read_text(encoding="utf-8"))


def ingestar(usar_fallback=True):
    """Ejecuta la ingesta y devuelve la ruta del archivo crudo."""
    datos = descargar_api()
    if datos is None:
        if not usar_fallback:
            log.error("No se pudieron obtener datos de la API y el modo sin fallback está activo.")
            sys.exit(1)
        datos = cargar_muestra_offline()
    else:
        log.info("Datos descargados de la API: %s días", len(datos["daily"]["time"]))
    settings.RAW_DIR.mkdir(parents=True, exist_ok=True)
    settings.RAW_FILE.write_text(json.dumps(datos), encoding="utf-8")
    log.info("Datos crudos guardados en %s", settings.RAW_FILE.relative_to(settings.BASE_DIR))
    return settings.RAW_FILE


if __name__ == "__main__":
    ingestar()
