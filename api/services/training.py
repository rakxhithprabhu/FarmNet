"""Lazy access to offline training entry points for the legacy train endpoints."""

from __future__ import annotations

from typing import Any


def train_disease(dataset_root: str) -> dict[str, Any]:
    from training.train_disease import train

    return train(dataset_root)


def train_yield() -> dict[str, Any]:
    from training.train_yield import train_and_select

    return train_and_select()


def clear_disease_model_cache() -> None:
    from modules.disease_detection.predict import clear_model_cache

    clear_model_cache()
