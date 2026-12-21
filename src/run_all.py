"""Run the whole pipeline in order: python -m src.run_all"""
import importlib

STEPS = ["download", "join", "features", "robust", "mixture", "boosting", "maps"]


def main() -> None:
    for step in STEPS:
        print(f"== {step} ==", flush=True)
        importlib.import_module(f"src.{step}").main()


if __name__ == "__main__":
    main()
