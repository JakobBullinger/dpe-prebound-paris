"""Run the whole pipeline in order: python -m src.run_all"""
import importlib

# Steps are added here as their task is implemented (TASKS.md).
STEPS = ["download", "join", "descriptive", "robust", "mixture", "panel", "weather", "features", "boosting", "maps", "report_numbers"]


def main() -> None:
    for step in STEPS:
        print(f"== {step} ==", flush=True)
        importlib.import_module(f"src.{step}").main()


if __name__ == "__main__":
    main()
