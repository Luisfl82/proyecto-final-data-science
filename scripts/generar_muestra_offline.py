"""Genera data/raw/clima_muestra_offline.json con la MISMA estructura que responde Open-Meteo.
Se usa como plan B si la API no responde. Los datos son simulados."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2024)
fechas = pd.date_range("2022-01-01", "2024-12-31", freq="D")
n = len(fechas)
dia_anio = fechas.dayofyear.values
estacional = np.sin((dia_anio - 80) / 365 * 2 * np.pi)           # +1 en verano austral aprox.
llueve = np.zeros(n, dtype=bool)
for t in range(n):
    p = 0.16 + 0.07 * (estacional[t] > 0.3) + (0.38 if t > 0 and llueve[t - 1] else 0)
    llueve[t] = rng.random() < p
tmax = 19 + 8 * estacional + rng.normal(0, 2.2, n) - 2.5 * llueve
amplitud = np.clip(10 + 2 * estacional + rng.normal(0, 1.8, n) - 4 * llueve, 2, None)
tmin = tmax - amplitud
precip = np.where(llueve, rng.gamma(1.4, 6, n) + 1.2, np.where(rng.random(n) < 0.08, rng.uniform(0, 0.8, n), 0))
viento = np.clip(16 + rng.normal(0, 5, n) + 6 * llueve, 3, None)

def con_nulos(v, k):
    v = np.round(v, 1).astype(object)
    v[rng.choice(n, k, replace=False)] = None                      # algunos nulos, como pasa en datos reales
    return v.tolist()

datos = {"latitude": -34.92, "longitude": -57.95, "timezone": "America/Argentina/Buenos_Aires",
         "daily_units": {"time": "iso8601", "temperature_2m_max": "C", "temperature_2m_min": "C",
                         "precipitation_sum": "mm", "wind_speed_10m_max": "km/h"},
         "daily": {"time": fechas.strftime("%Y-%m-%d").tolist(),
                   "temperature_2m_max": con_nulos(tmax, 6), "temperature_2m_min": con_nulos(tmin, 6),
                   "precipitation_sum": con_nulos(precip, 5), "wind_speed_10m_max": con_nulos(viento, 5)}}
destino = Path(__file__).resolve().parents[1] / "data" / "raw" / "clima_muestra_offline.json"
destino.write_text(json.dumps(datos), encoding="utf-8")
print("Creado", destino.name, "con", n, "días")
