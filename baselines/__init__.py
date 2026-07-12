# baselines/__init__.py
import sys
from pathlib import Path

_BASELINES_DIR = Path(__file__).resolve().parent
if str(_BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(_BASELINES_DIR))

from AOD import AODnet
from FFA import FFA
