"""Two-stage EfficientNet-B0 disease classifier training and evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config.settings import (
    BASE_DIR,
    DISEASE_BATCH_SIZE,
    DISEASE_CLASS_NAMES_PATH,
    DISEASE_DATASET_DIR,
    DISEASE_EPOCHS,
    DISEASE_FINE_TUNE_LEARNING_RATE,
    DISEASE_IMAGE_SIZE,
    DISEASE_LEARNING_RATE,
    DISEASE_MODEL_PATH,
    DISEASE_SEED,
    MODEL_DIR,
)
from modules.disease_detection.preprocessing import (
    balance_training_split,
    compute_class_weights,
    dataset_info,
    make_dataset,
    split_dataset,
)

logger = logging.getLogger(__name__)

DISEASE_METADATA_PATH = MODEL_DIR / "disease_metadata.json"
DISEASE_REPORT_PATH = BASE_DIR / "reports" / "disease" / "evaluation_report.json"


def _build_model(
    num_classes: int,
    weights: str | None = "imagenet",
    allow_random_fallback: bool = False,
) -> tf.keras.Model:
    """Build the EfficientNet-B0 classification architecture."""
    try:
        # Instantiate without a custom name so Keras resolves `efficientnetb0_notop.h5`
        # instead of `<custom_name>_notop.h5`, then assign the expected layer name.
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_shape=(*DISEASE_IMAGE_SIZE, 3),
        )
        backbone.name = "efficientnetb0_backbone"
    except Exception as exc:
        if weights != "imagenet" or not allow_random_fallback:
            raise RuntimeError(
                f"Failed to load EfficientNet-B0 weights={weights!r}: {exc}"
            ) from exc
        logger.warning(
            "Could not load EfficientNet-B0 ImageNet weights (%s). "
            "Continuing with randomly initialized weights.",
            exc,
        )
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=None,
            input_shape=(*DISEASE_IMAGE_SIZE, 3),
        )
        backbone.name = "efficientnetb0_backbone"

    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*DISEASE_IMAGE_SIZE, 3), name="image")
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.BatchNormalization(name="head_batch_norm")(features)
    features = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(features)
    features = tf.keras.layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="classifier_dense",
    )(features)
    features = tf.keras.layers.Dropout(0.3, name="head_dropout_2")(features)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="disease_output")(features)
    return tf.keras.Model(inputs, outputs, name="disease_efficientnet_b0")


<<<<<<< Updated upstream
def _callbacks() -> list[tf.keras.callbacks.Callback]:
    DISEASE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2),
        tf.keras.callbacks.ModelCheckpoint(DISEASE_MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]
=======
def _build_head_model(feature_dim: int, num_classes: int) -> tf.keras.Model:
    """Build a standalone classifier head matching the full model's head layers."""
    inputs = tf.keras.Input(shape=(feature_dim,), name="gap_features")
    x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(inputs)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="classifier_dense",
    )(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="disease_output")(x)
    return tf.keras.Model(inputs, outputs, name="disease_classifier_head")


def _extract_embeddings(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract GlobalAveragePooling2D embeddings and labels in one pass."""
    extractor = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer("global_average_pooling").output,
    )
    all_features: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch_images, batch_labels in dataset:
        feats = extractor(batch_images, training=False).numpy()
        all_features.append(feats)
        all_labels.append(batch_labels.numpy())
    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)
>>>>>>> Stashed changes


def _sync_head_weights(full_model: tf.keras.Model, head_model: tf.keras.Model) -> None:
    """Copy trained head weights from the standalone head into the full model."""
    for layer_name in ("head_batch_norm", "classifier_dense", "disease_output"):
        full_model.get_layer(layer_name).set_weights(
            head_model.get_layer(layer_name).get_weights()
        )


def _unfreeze_top_backbone_layers(model: tf.keras.Model, num_layers: int = 30) -> None:
    """Unfreeze top convolutional layers while keeping all BatchNorm layers frozen."""
    backbone = model.get_layer("efficientnetb0_backbone")
    backbone.trainable = True
    cutoff = max(len(backbone.layers) - num_layers, 0)
    for index, layer in enumerate(backbone.layers):
        if index < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def train(
    dataset_root: str | Path = DISEASE_DATASET_DIR,
    epochs: int = DISEASE_EPOCHS,
    fine_tune_epochs: int = 4,
    batch_size: int = DISEASE_BATCH_SIZE,
    lr: float = DISEASE_LEARNING_RATE,
    fine_tune_lr: float = 4e-5,
    max_train_per_class: int | None = 250,
    min_train_per_class: int | None = 40,
    save: bool = True,
) -> dict:
    """Train in two stages with class balancing and evaluate on the full test split."""
    tf.keras.utils.set_random_seed(DISEASE_SEED)

    resolved_root, class_names, image_count = dataset_info(dataset_root)
    num_classes = len(class_names)
    if save:
        DISEASE_CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(DISEASE_CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
            json.dump({str(index): name for index, name in enumerate(class_names)}, file, indent=2)

    logger.info("Disease dataset: %s (%d classes, %d images)", resolved_root, num_classes, image_count)

    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = split_dataset(
        resolved_root, seed=DISEASE_SEED
    )

    # Apply class balancing on large datasets (skip for tiny unit-test datasets).
    if len(train_paths) >= 500:
        bal_train_paths, bal_train_labels = balance_training_split(
            train_paths,
            train_labels,
            max_per_class=max_train_per_class,
            min_per_class=min_train_per_class,
            seed=DISEASE_SEED,
        )
    else:
        bal_train_paths, bal_train_labels = train_paths, train_labels

    extract_batch_size = max(batch_size, 64) if len(train_paths) >= 500 else batch_size
    model = _build_model(num_classes)

    # ------------------------------------------------------------------
    # Stage 1: Fast feature-extraction head training on cached embeddings
    # ------------------------------------------------------------------
    logger.info(
        "Stage 1: Extracting frozen EfficientNet-B0 embeddings for %d train and %d val images...",
        len(bal_train_paths),
        len(val_paths),
    )
    train_clean_ds = make_dataset(bal_train_paths, bal_train_labels, extract_batch_size, training=False)
    x_train, y_train = _extract_embeddings(model, train_clean_ds)

    # Add one augmented pass on full training runs for stronger regularization.
    if len(train_paths) >= 500:
        train_aug_ds = make_dataset(bal_train_paths, bal_train_labels, extract_batch_size, training=True)
        x_aug, y_aug = _extract_embeddings(model, train_aug_ds)
        x_train = np.concatenate([x_train, x_aug], axis=0)
        y_train = np.concatenate([y_train, y_aug], axis=0)

    val_ds_extract = make_dataset(val_paths, val_labels, extract_batch_size, training=False)
    x_val, y_val = _extract_embeddings(model, val_ds_extract)

    class_weights = compute_class_weights(y_train.tolist())
    sample_weights = np.asarray([class_weights[int(lbl)] for lbl in y_train], dtype=np.float32)

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    head_model = _build_head_model(x_train.shape[1], num_classes)
    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    head_epochs = max(epochs, 25) if len(train_paths) >= 500 else epochs
    stage1_history = head_model.fit(
        x_train,
        y_train_oh,
        sample_weight=sample_weights,
        validation_data=(x_val, y_val_oh),
        epochs=head_epochs,
        batch_size=128,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=6, restore_best_weights=True
            ),
        ],
        verbose=2,
    )

    _sync_head_weights(model, head_model)
    stage1_train_acc = float(accuracy_score(y_train, np.argmax(head_model.predict(x_train, verbose=0), axis=1)))
    stage1_val_acc = float(accuracy_score(y_val, np.argmax(head_model.predict(x_val, verbose=0), axis=1)))
    logger.info("Stage 1 complete — train_acc=%.4f, val_acc=%.4f", stage1_train_acc, stage1_val_acc)

    best_val_acc = stage1_val_acc
    if save:
        DISEASE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(DISEASE_MODEL_PATH)

    # ------------------------------------------------------------------
    # Stage 2: Fine-tuning top backbone layers (BatchNorm stays frozen)
    # ------------------------------------------------------------------
    stage2_val_acc = stage1_val_acc
    stage2_history_dict: dict[str, list[float]] = {}
    if fine_tune_epochs > 0:
        if len(train_paths) >= 500:
            ft_train_paths, ft_train_labels = balance_training_split(
                train_paths,
                train_labels,
                max_per_class=120,
                min_per_class=30,
                seed=DISEASE_SEED + 1,
            )
            ft_val_paths, ft_val_labels = balance_training_split(
                val_paths,
                val_labels,
                max_per_class=60,
                min_per_class=None,
                seed=DISEASE_SEED + 1,
            )
        else:
            ft_train_paths, ft_train_labels = bal_train_paths, bal_train_labels
            ft_val_paths, ft_val_labels = val_paths, val_labels

        ft_train_ds = make_dataset(ft_train_paths, ft_train_labels, batch_size, training=True)
        ft_val_ds = make_dataset(ft_val_paths, ft_val_labels, extract_batch_size, training=False)

        # Measure Stage 1 baseline on the exact same validation dataset used for checkpointing.
        ft_val_true = np.asarray(ft_val_labels, dtype=np.int32)
        stage1_ft_val_preds = np.argmax(model.predict(ft_val_ds, verbose=0), axis=1)
        baseline_ft_val_acc = float(accuracy_score(ft_val_true, stage1_ft_val_preds))

        _unfreeze_top_backbone_layers(model, num_layers=30)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr or DISEASE_FINE_TUNE_LEARNING_RATE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks: list[tf.keras.callbacks.Callback] = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=2, restore_best_weights=True
            ),
        ]
        stage2_candidate_path = DISEASE_MODEL_PATH.with_name(f"{DISEASE_MODEL_PATH.stem}_stage2_tmp.keras")
        if save:
            callbacks.append(
                tf.keras.callbacks.ModelCheckpoint(
                    str(stage2_candidate_path),
                    monitor="val_accuracy",
                    save_best_only=True,
                    initial_value_threshold=baseline_ft_val_acc,
                )
            )

        ft_hist = model.fit(
            ft_train_ds,
            validation_data=ft_val_ds,
            class_weight=compute_class_weights(ft_train_labels),
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=2,
        )
        stage2_history_dict = {
            k: [float(v) for v in vals] for k, vals in ft_hist.history.items()
        }
        stage2_ft_val_preds = np.argmax(model.predict(ft_val_ds, verbose=0), axis=1)
        stage2_ft_val_acc = float(accuracy_score(ft_val_true, stage2_ft_val_preds))
        if stage2_ft_val_acc > baseline_ft_val_acc:
            candidate_model = (
                tf.keras.models.load_model(stage2_candidate_path)
                if (save and stage2_candidate_path.exists())
                else model
            )
            if len(ft_val_paths) < len(val_paths):
                full_val_preds = np.argmax(candidate_model.predict(val_ds_extract, verbose=0), axis=1)
                stage2_val_acc = float(accuracy_score(y_val, full_val_preds))
            else:
                stage2_val_acc = stage2_ft_val_acc
            if stage2_val_acc >= stage1_val_acc:
                best_val_acc = stage2_val_acc
                if save and stage2_candidate_path.exists():
                    stage2_candidate_path.replace(DISEASE_MODEL_PATH)
        if stage2_candidate_path.exists():
            stage2_candidate_path.unlink(missing_ok=True)
        logger.info("Stage 2 complete — val_acc=%.4f (best=%.4f)", stage2_val_acc, best_val_acc)

    # ------------------------------------------------------------------
    # Final Evaluation on Full Untouched Test Split
    # ------------------------------------------------------------------
    eval_model = tf.keras.models.load_model(DISEASE_MODEL_PATH) if save else model
    test_ds = make_dataset(test_paths, test_labels, extract_batch_size, training=False)
    true_labels = np.asarray(test_labels, dtype=np.int32)
    probabilities = eval_model.predict(test_ds, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)

    test_acc = float(accuracy_score(true_labels, predicted_labels))
    cm = confusion_matrix(true_labels, predicted_labels, labels=range(num_classes))
    cls_report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": test_acc,
        "precision_macro": float(precision_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(true_labels, predicted_labels, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(true_labels, predicted_labels, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(true_labels, predicted_labels, average="weighted", zero_division=0)),
        "stage1_train_accuracy": stage1_train_acc,
        "stage1_val_accuracy": stage1_val_acc,
        "best_val_accuracy": best_val_acc,
        "generalization_gap": round(stage1_train_acc - test_acc, 4),
        "train_samples_raw": len(train_paths),
        "train_samples_balanced": len(bal_train_paths),
        "val_samples": len(val_paths),
        "test_samples": len(test_paths),
        "confusion_matrix": cm.tolist(),
        "per_class_report": cls_report,
        "stage1_history": {k: [float(v) for v in vals] for k, vals in stage1_history.history.items()},
        "stage2_history": stage2_history_dict,
    }

    summary = {"num_classes": num_classes, "class_names": class_names, **metrics}
    if save:
        with open(DISEASE_CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
            json.dump({str(index): name for index, name in enumerate(class_names)}, file, indent=2)
        DISEASE_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "architecture": "EfficientNetB0 (ImageNet transfer learning + fine-tuning)",
            "input_shape": [*DISEASE_IMAGE_SIZE, 3],
            "num_classes": num_classes,
            "class_names": class_names,
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1_weighted": metrics["f1_weighted"],
            "best_val_accuracy": best_val_acc,
            "train_samples_raw": len(train_paths),
            "val_samples": len(val_paths),
            "test_samples": len(test_paths),
        }
        with open(DISEASE_METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)
        DISEASE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(DISEASE_REPORT_PATH, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
        logger.info("Model saved to %s and report to %s", DISEASE_MODEL_PATH, DISEASE_REPORT_PATH)

    return summary


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python -m modules.disease_detection.train [dataset_root]")
    dataset_root = sys.argv[1] if len(sys.argv) == 2 else DISEASE_DATASET_DIR
    result = train(dataset_root)
    printable = {
        k: v
        for k, v in result.items()
        if k not in {"confusion_matrix", "per_class_report", "stage1_history", "stage2_history", "class_names"}
    }
    print(json.dumps(printable, indent=2))
