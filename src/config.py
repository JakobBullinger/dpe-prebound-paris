"""Shared paths and constants."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS_JSON = RESULTS / "results.json"

ENEDIS_YEAR = 2024
ENEDIS_YEARS = list(range(2018, 2026))  # Enedis panel years (calendar years)
