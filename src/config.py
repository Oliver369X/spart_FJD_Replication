"""
Configuración centralizada del proyecto.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "resultados"
FIGURES_DIR = BASE_DIR / "figuras"

# API Keys
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# Modelos de Mistral disponibles
MISTRAL_MODELS = {
    "small": "mistral-large-2411",
    "medium": "mistral-medium-latest",
    "large": "mistral-large-latest",
    "codestral": "codestral-latest"
}

# Configuración por defecto
DEFAULT_MODEL = "mistral-large-2411"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 150
