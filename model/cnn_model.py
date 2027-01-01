"""
Real-Time Lung Cancer Detection Using CNN
CNN Model Architecture
Authors: Ankita Meher & Kabita Naik
Rajendra University | 2023-2026
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.regularizers import l2
import os


# ─────────────────────────────────────────────
# IMAGE CONFIG
# ─────────────────────────────────────────────
IMG_SIZE    = 224          # Input image dimensions (224×224)
CHANNELS    = 3            # RGB channels
NUM_CLASSES = 2            # Benign vs Malignant
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, CHANNELS)


def build_custom_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, dropout_rate=0.5):
    """
    Custom CNN architecture designed for lung CT scan classification.

    Architecture:
        Block 1: Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool → Dropout
        Block 2: Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool → Dropout
        Block 3: Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool → Dropout
        Block 4: Conv(256)→ BN → ReLU → Conv(256)→ BN → ReLU → MaxPool → Dropout
        Head:    Flatten → Dense(512) → BN → Dropout → Dense(num_classes, softmax)
    """
    model = Sequential(name="LungCancer_CNN")

    # ── Block 1 ──────────────────────────────
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4), input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Block 2 ──────────────────────────────
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Block 3 ──────────────────────────────
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.30))

    # ── Block 4 ──────────────────────────────
    model.add(Conv2D(256, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(Conv2D(256, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.40))

    # ── Classification Head ───────────────────
    model.add(Flatten())
    model.add(Dense(512, activation='relu', kernel_regularizer=l2(1e-4)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))
    model.add(Dense(num_classes, activation='softmax', name="output"))

    return model


def build_transfer_model(base="vgg16", num_classes=NUM_CLASSES,
                          input_shape=INPUT_SHAPE, dropout_rate=0.5):
    """
    Transfer-learning variant using VGG16 or ResNet50 pre-trained on ImageNet.
    Fine-tune the top layers while keeping lower feature extractors frozen.

    Args:
        base       : 'vgg16' | 'resnet50' | 'mobilenetv2'
        num_classes: Number of output classes
        input_shape: (H, W, C)
        dropout_rate: Fraction of units to drop

    Returns:
        Compiled Keras Model
    """
    inp = Input(shape=input_shape)

    if base == "vgg16":
        base_model = tf.keras.applications.VGG16(
            weights="imagenet", include_top=False, input_tensor=inp)
    elif base == "resnet50":
        base_model = tf.keras.applications.ResNet50(
            weights="imagenet", include_top=False, input_tensor=inp)
    elif base == "mobilenetv2":
        base_model = tf.keras.applications.MobileNetV2(
            weights="imagenet", include_top=False, input_tensor=inp)
    else:
        raise ValueError(f"Unknown base model: {base}")

    # Freeze all base layers initially
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)
    out = Dense(num_classes, activation="softmax", name="output")(x)

    model = Model(inputs=inp, outputs=out,
                  name=f"LungCancer_{base.upper()}")
    return model


def compile_model(model, learning_rate=1e-4):
    """Compile with Adam optimizer and categorical cross-entropy."""
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")]
    )
    return model


def get_callbacks(checkpoint_path="model/best_model.keras",
                  log_dir="logs/"):
    """Standard callbacks for training."""
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    return [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]


if __name__ == "__main__":
    # Quick sanity check
    cnn = build_custom_cnn()
    cnn = compile_model(cnn)
    cnn.summary()
    print("\n✅ Custom CNN built successfully.")

    tl = build_transfer_model(base="vgg16")
    tl = compile_model(tl)
    tl.summary()
    print("\n✅ VGG16 Transfer Learning model built successfully.")
