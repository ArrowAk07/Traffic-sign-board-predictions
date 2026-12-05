"""Command-line interface for SignSense."""

from __future__ import annotations

import argparse
import json

from .dataset import audit_dataset
from .inference import save_prediction
from .training import train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signsense", description="Local traffic-sign intelligence toolkit")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate a YOLO data.yaml")
    validate.add_argument("--data", required=True)
    training = commands.add_parser("train", help="Train a YOLO detector")
    training.add_argument("--data", required=True)
    training.add_argument("--epochs", type=int, default=60)
    training.add_argument("--image-size", type=int, default=640)
    training.add_argument("--model", default="yolo11n.pt")
    training.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="Run inference on one image")
    predict.add_argument("--weights", required=True)
    predict.add_argument("--source", required=True)
    predict.add_argument("--output-dir", default="outputs")
    predict.add_argument("--confidence", type=float, default=0.4)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "validate":
        audit = audit_dataset(args.data)
        print(json.dumps(audit.to_dict(), indent=2))
        if not audit.passed:
            raise SystemExit(1)
    elif args.command == "train":
        print(f"Training artifacts written to: {train(args.data, args.epochs, args.image_size, args.model, args.seed)}")
    elif args.command == "predict":
        report = save_prediction(args.weights, args.source, args.output_dir, args.confidence)
        print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
