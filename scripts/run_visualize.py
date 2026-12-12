"""CLI entry point for evaluation and visualization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorflow import keras

from src.config import load_config
from src.data import make_df, make_test_generator
from src.evaluate import evaluate_on_test, save_evaluation_artifacts
from src.io_utils import (
    assert_results_dir_writable,
    ensure_results_dirs,
    load_classes,
    set_seed,
)
from src.visualize import run_visualization


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model and generate figures"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively in addition to saving them",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting metrics/predictions/figures in results_dir",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config.training.seed)

    model_path = config.paths.model_path
    classes_path = config.paths.classes_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run training first."
        )
    if not classes_path.is_file():
        raise FileNotFoundError(
            f"Class order file not found at {classes_path}. Run training first."
        )

    assert_results_dir_writable(
        config.paths.results_dir, mode="evaluate", force=args.force
    )

    ensure_results_dirs(config.paths.results_dir)

    classes = load_classes(classes_path)
    model = keras.models.load_model(str(model_path))

    test_df = make_df(config.paths.test_dir)
    test_gen = make_test_generator(
        test_df,
        classes=classes,
        img_size=config.training.img_size,
        batch=config.training.batch,
    )

    results = evaluate_on_test(model, test_gen, test_df, classes)
    save_evaluation_artifacts(results, config.paths, classes)
    run_visualization(
        results, classes, config.paths.figures_dir, show=args.show,
        backbone=config.training.backbone,
    )

    print(f"Figures saved to {config.paths.figures_dir}")
    print(f"Predictions saved to {config.paths.predictions_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
