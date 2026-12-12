"""Verificación automática del proyecto final.

Comprueba los criterios de la consigna (completitud, calidad técnica, portabilidad y métricas de ML)
y muestra OK / FALLA con la evidencia. No necesita instalar nada (solo biblioteca estándar).
Uso (desde la carpeta del repositorio):   python verificar_entrega.py
Conviene ejecutarlo DESPUÉS de `python main.py`, para que también compruebe las métricas.
"""
import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
res = []


def chequear(nombre, condicion, evidencia=""):
    res.append((nombre, bool(condicion), evidencia))


def leer(ruta):
    p = RAIZ / ruta
    return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""


codigo = {f: leer(f) for f in ["main.py", "config/settings.py", "src/ingesta.py", "src/procesamiento.py",
                                 "src/persistencia.py", "src/modelo.py"]}
todo_py = "\n".join(codigo.values())
readme = leer("README.md")
reqs = leer("requirements.txt").lower()
env_ej = leer(".env.example")
gitignore = leer(".gitignore")

# Estructura y archivos pedidos
for f in ["README.md", "requirements.txt", ".env.example", ".gitignore", "main.py", "config/settings.py",
          "src/ingesta.py", "src/procesamiento.py", "src/persistencia.py", "src/modelo.py", "docs/arquitectura.md"]:
    chequear(f"Existe {f}", (RAIZ / f).exists(), f)

# Completitud: cada etapa con su herramienta
chequear("Ingesta: consume una API con requests", "requests.get" in codigo["src/ingesta.py"], "src/ingesta.py")
chequear("Ingesta: usa .env (python-dotenv)", "load_dotenv" in codigo["config/settings.py"], "config/settings.py")
chequear("ETL: usa Polars", "import polars" in codigo["src/procesamiento.py"], "src/procesamiento.py")
chequear("ETL: usa DuckDB", "import duckdb" in codigo["src/procesamiento.py"], "src/procesamiento.py")
chequear("Base de datos: usa SQLAlchemy 2.0", "sqlalchemy" in codigo["src/persistencia.py"].lower(), "src/persistencia.py")
chequear("ML: lee los datos desde la base de datos", "get_engine" in codigo["src/modelo.py"] and "read_sql" in codigo["src/modelo.py"], "src/modelo.py")
chequear("ML: usa Pipeline y ColumnTransformer", "Pipeline" in codigo["src/modelo.py"] and "ColumnTransformer" in codigo["src/modelo.py"], "src/modelo.py")
chequear("ML: optimiza hiperparámetros con GridSearchCV", "GridSearchCV" in codigo["src/modelo.py"], "src/modelo.py")
chequear("ML: exporta métricas finales", "metricas_finales.json" in codigo["src/modelo.py"], "reports/metricas_finales.json")

# Calidad técnica
chequear("Manejo de errores en la ingesta", "try:" in codigo["src/ingesta.py"] and "except" in codigo["src/ingesta.py"], "try/except en src/ingesta.py")
chequear("Sin rutas absolutas en el código", not re.search(r"[A-Za-z]:\\\\|C:/Users|/home/|/Users/", todo_py), "se usan rutas relativas con pathlib")
chequear("Sin credenciales escritas en el código",
         not re.search(r"""(api[_-]?key|token|password|secret)\s*=\s*["'][^"']+["']""", todo_py, re.I), "las llaves viven en .env")

# Portabilidad
for lib in ["polars", "duckdb", "sqlalchemy", "scikit-learn", "pandas", "requests", "python-dotenv"]:
    chequear(f"requirements.txt incluye {lib}", lib in reqs, lib)
chequear(".env.example tiene las variables de configuración", "API_URL" in env_ej and "DB_URL" in env_ej, ".env.example")
chequear(".gitignore excluye .env", re.search(r"^\.env\s*$", gitignore, re.M), ".gitignore")

# README
for titulo in ["Qué problema resuelve", "Instalación", "Uso", "Resultados del modelo"]:
    chequear(f"README: sección «{titulo}»", titulo in readme, "README.md")
chequear("README: sin textos pendientes de completar", "<tu-usuario>" not in readme and "<nombre" not in readme, "comandos de clonado completos")
chequear("README: explica pip install -r requirements.txt", "pip install -r requirements.txt" in readme, "sección 4")

# Métricas de ML (se comprueban después de ejecutar python main.py)
m_ruta = RAIZ / "reports" / "metricas_finales.json"
chequear("reports/metricas_finales.json existe (ejecutar python main.py)", m_ruta.exists(), "reports/metricas_finales.json")
chequear("reports/matriz_confusion.png existe", (RAIZ / "reports" / "matriz_confusion.png").exists(), "reports/matriz_confusion.png")
if m_ruta.exists():
    m = json.loads(m_ruta.read_text(encoding="utf-8"))
    chequear("Métricas completas (accuracy, precision, recall, f1, roc_auc)",
             all(k in m for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]), f"f1={m.get('f1')}")
    chequear("Sin overfitting evidente (brecha F1 train-test <= 0.10)", m.get("brecha_f1_train_test", 1) <= 0.10,
             f"brecha={m.get('brecha_f1_train_test')}")
    chequear("README muestra las métricas reales", f"{m['accuracy']:.3f}" in readme, "tabla de la sección 6")

ancho = max(len(n) for n, _, _ in res)
for nombre, ok, ev in res:
    print(f"[{'OK   ' if ok else 'FALLA'}] {nombre.ljust(ancho)}  ->  {ev}")
fallas = [r for r in res if not r[1]]
print(f"\nResultado: {len(res) - len(fallas)} de {len(res)} comprobaciones correctas.")
sys.exit(1 if fallas else 0)
