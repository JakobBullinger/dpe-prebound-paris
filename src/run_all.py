"""Run the whole pipeline in order: python -m src.run_all"""
import importlib

import numpy as np

from src.config import SEED

# Execution order: each step only reads outputs of the steps above it (the order is not strictly by stage, because some
# checks and predictions build on each other). The France modules (src/france/) need the national data and are not here.
STEPS = ["data.download", "data.join", "explain.descriptive", "explain.robust", "explain.mixture", "data.features",
         "predict.boosting", "report.maps", "data.download_panel", "data.panel", "data.weather", "explain.thermo",
         "explain.enduse", "explain.mixreg", "explain.measerr", "explain.mixreg_corrected", "explain.theta_me",
         "explain.size_check", "data.download_iris", "checks.avg_robust", "checks.crisis_context", "explain.hetero",
         "predict.conformal", "checks.audit_checks", "checks.spec_table", "report.app_data", "report.report_numbers"]


def main() -> None:
    for step in STEPS:
        print(f"== {step} ==", flush=True)
        np.random.seed(SEED)  # some libraries (e.g. SHAP's beeswarm jitter) draw from the global NumPy generator
        importlib.import_module(f"src.{step}").main()


if __name__ == "__main__":
    main()
