"""Command-line entry point for crop recommendation model training."""

from __future__ import annotations

import json

from modules.recommendation.crop_predictor import train_model


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))
