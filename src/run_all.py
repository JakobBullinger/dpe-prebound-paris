"""Run the whole pipeline in order: python -m src.run_all"""
import importlib

# Steps are added here as their task is implemented (TASKS.md).
V0_STEPS = ["download", "join", "descriptive", "robust", "mixture", "features", "boosting", "maps"]
V2_STEPS = ["v2.download", "v2.panel", "v2.weather", "v2.thermo", "v2.enduse", "v2.mixreg"]
STEPS = V0_STEPS + V2_STEPS + ["report_numbers"]


def main() -> None:
    for step in STEPS:
        print(f"== {step} ==", flush=True)
        importlib.import_module(f"src.{step}").main()


if __name__ == "__main__":
    main()
