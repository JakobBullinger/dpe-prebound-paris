"""Run the whole pipeline in order: python -m src.run_all"""
import importlib

import numpy as np

from src.config import SEED

# Steps are added here as their task is implemented (TASKS.md).
V0_STEPS = ["download", "join", "descriptive", "robust", "mixture", "features", "boosting", "maps"]
V2_STEPS = ["v2.download", "v2.panel", "v2.weather", "v2.thermo", "v2.enduse", "v2.mixreg", "v2.measerr", "v2.mixreg_corrected"]
V3_STEPS = ["v3.theta_me", "v3.size_check", "v3.download_iris", "v3.avg_robust", "v3.crisis_context", "v3.hetero", "v3.conformal",
            "v3.audit_checks", "v3.spec_table", "v3.app_data"]
STEPS = V0_STEPS + V2_STEPS + V3_STEPS + ["v2.report_numbers"]


def main() -> None:
    for step in STEPS:
        print(f"== {step} ==", flush=True)
        np.random.seed(SEED)  # some libraries (e.g. SHAP's beeswarm jitter) draw from the global NumPy generator
        importlib.import_module(f"src.{step}").main()


if __name__ == "__main__":
    main()
