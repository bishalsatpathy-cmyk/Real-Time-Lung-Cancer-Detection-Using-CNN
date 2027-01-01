"""
Real-Time Lung Cancer Detection Using CNN
Training Script
Authors: Bishal Kumar Satpathy
Rajendra University | 2023-2026

Usage:
    python train.py                           # default custom CNN
    python train.py --model vgg16             # VGG16 transfer learning
    python train.py --model resnet50          # ResNet50 transfer learning
    python train.py --data_dir path/to/data   # custom dataset path
"""

import argparse
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import seaborn as sns

# Local imports
from model.cnn_model import (
    build_custom_cnn, build_transfer_model,
    compile_model, get_callbacks, IMG_SIZE, NUM_CLASSES
)
from utils.preprocessing import load_dataset


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BATCH_SIZE   = 32
EPOCHS       = 50
LEARNING_RATE = 1e-4
RANDOM_SEED  = 42


# ─────────────────────────────────────────────────────────────────────────────
# DATA AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
def get_data_generators(X_train, y_train, X_val, y_val,
                        batch_size: int = BATCH_SIZE):
    """
    ImageDataGenerator with augmentation for training,
    no augmentation for validation.
    """
    train_gen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest"
    )
    val_gen = ImageDataGenerator()   # only rescaling (already done in preprocessing)

    train_flow = train_gen.flow(X_train, y_train, batch_size=batch_size,
                                seed=RANDOM_SEED)
    val_flow   = val_gen.flow(X_val,   y_val,   batch_size=batch_size,
                               shuffle=False)
    return train_flow, val_flow


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_history(history, save_dir="results/"):
    """Plot accuracy & loss curves and save to disk."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Acc",  color="#2196F3")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    color="#F44336")
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", color="#4CAF50")
    axes[1].plot(history.history["val_loss"], label="Val Loss",   color="#FF9800")
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Training history saved → {path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_dir="results/"):
    """Plot and save confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor="white")
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label"); plt.ylabel("True Label")
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Confusion matrix saved → {path}")


def plot_roc_curve(y_true, y_prob, save_dir="results/"):
    """Plot ROC-AUC curve."""
    os.makedirs(save_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#2196F3", lw=2,
             label=f"ROC curve (AUC = {auc:.4f})")
    plt.plot([0,1],[0,1], "k--", lw=1)
    plt.xlim([-0.01, 1.01]); plt.ylim([-0.01, 1.01])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC – AUC Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 ROC curve saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("\n" + "="*60)
    print("  LUNG CANCER DETECTION — CNN TRAINING")
    print("="*60)
    print(f"  Model      : {args.model}")
    print(f"  Data dir   : {args.data_dir}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print("="*60 + "\n")

    # ── Load data ──────────────────────────────────────────────────────────
    X, y, class_names = load_dataset(args.data_dir, size=IMG_SIZE)
    if len(X) == 0:
        print("❌ No images found. Please check your data directory structure:")
        print("   dataset/")
        print("     benign/")
        print("     malignant/")
        return

    # One-hot encode
    y_cat = to_categorical(y, num_classes=NUM_CLASSES)

    # Train/Val/Test split (70 / 15 / 15)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_cat, test_size=0.15, random_state=RANDOM_SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED,
        stratify=np.argmax(y_temp, axis=1))

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── Build model ───────────────────────────────────────────────────────
    if args.model == "custom":
        model = build_custom_cnn()
    else:
        model = build_transfer_model(base=args.model)
    model = compile_model(model, learning_rate=LEARNING_RATE)
    model.summary()

    # ── Data generators ───────────────────────────────────────────────────
    train_flow, val_flow = get_data_generators(
        X_train, y_train, X_val, y_val, BATCH_SIZE)

    # ── Train ─────────────────────────────────────────────────────────────
    callbacks = get_callbacks(
        checkpoint_path="model/best_model.keras",
        log_dir="logs/fit/"
    )

    history = model.fit(
        train_flow,
        epochs=EPOCHS,
        validation_data=val_flow,
        callbacks=callbacks,
        verbose=1
    )

    # ── Fine-tune (transfer learning only) ────────────────────────────────
    if args.model != "custom":
        print("\n🔧 Fine-tuning: unfreezing last 20 layers …")
        for layer in model.layers[-20:]:
            layer.trainable = True
        model = compile_model(model, learning_rate=LEARNING_RATE / 10)
        model.fit(
            train_flow,
            epochs=10,
            validation_data=val_flow,
            callbacks=callbacks,
            verbose=1
        )

    # ── Evaluate on test set ──────────────────────────────────────────────
    print("\n📋 Evaluating on test set …")
    test_loss, test_acc, test_prec, test_rec, test_auc = model.evaluate(
        X_test, y_test, verbose=0)

    print(f"\n  Test Accuracy  : {test_acc*100:.2f}%")
    print(f"  Test Precision : {test_prec*100:.2f}%")
    print(f"  Test Recall    : {test_rec*100:.2f}%")
    print(f"  Test AUC       : {test_auc:.4f}")
    print(f"  Test Loss      : {test_loss:.4f}")

    # Detailed report
    y_prob  = model.predict(X_test, verbose=0)
    y_pred  = np.argmax(y_prob, axis=1)
    y_true  = np.argmax(y_test,  axis=1)
    print("\n" + classification_report(y_true, y_pred,
                                       target_names=class_names))

    # ── Save plots ────────────────────────────────────────────────────────
    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_roc_curve(y_true, y_prob[:, 1])

    # ── Save metrics JSON ─────────────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    metrics = {
        "test_accuracy":  round(float(test_acc),  4),
        "test_precision": round(float(test_prec), 4),
        "test_recall":    round(float(test_rec),  4),
        "test_auc":       round(float(test_auc),  4),
        "test_loss":      round(float(test_loss), 4),
        "model":          args.model,
        "epochs_trained": len(history.history["accuracy"])
    }
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Training complete. Best model saved to model/best_model.keras")
    print("   Run `python app.py` to launch the web interface.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train lung cancer CNN classifier")
    parser.add_argument(
        "--model", type=str, default="custom",
        choices=["custom", "vgg16", "resnet50", "mobilenetv2"],
        help="Model architecture to use")
    parser.add_argument(
        "--data_dir", type=str, default="dataset",
        help="Root directory containing benign/ and malignant/ sub-folders")
    args = parser.parse_args()
    train(args)
