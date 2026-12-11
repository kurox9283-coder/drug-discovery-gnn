"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

TOX21_TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
               "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]

ACTIVE_THRESHOLD_PCHEMBL = 6.5   # pChEMBL >= 6.5 (IC50 <= ~316 nM) counts as "active"
N_BITS, RADIUS = 2048, 2         # ECFP4
MAX_SMILES_LEN = 160
