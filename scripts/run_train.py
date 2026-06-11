"""CLI entry point for training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python -m scripts.run_train` from project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train InceptionV3 psoriasis classifier")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Training with dataset: {config.paths.dataset_dir}")
    train_model(config)
    print(f"Done. Model saved to {config.paths.model_path}")


if __name__ == "__main__":
    main()
