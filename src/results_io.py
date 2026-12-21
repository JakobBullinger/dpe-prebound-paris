"""Read/write results/results.json. Every number in the report comes from this file."""
import json

import numpy as np

from src.config import RESULTS, RESULTS_JSON


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def update(section: str, values: dict) -> None:
    """Replace one top-level section of results.json, keeping the others."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    data[section] = _clean(values)
    RESULTS_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def load() -> dict:
    return json.loads(RESULTS_JSON.read_text())
