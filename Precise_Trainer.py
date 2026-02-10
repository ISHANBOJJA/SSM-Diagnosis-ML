#best_SSM_detector1.keras
#SSM_detector_final1.keras
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# For thresholding + confusion matrix
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# =========================
# CONFIG
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

EPOCHS_HEAD = 8
EPOCHS_FINETUNE = 8

BASE_DIR = "melanoma-new-4_sorted"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# =========================
# HELPERS
# =========================
def count_trainable_params(model: tf.keras.Model) -> int:
    return int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))

def make_generators():
    train_gen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True
    )
    valid_gen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_gen  = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=True,
        seed=SEED
    )

    valid_data = valid_gen.flow_from_directory(
        VALID_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    test_data = test_gen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    return train_data, valid_data, test_data

def compute_class_weights(train_data):
    labels = train_data.classes
    count0 = np.sum(labels == 0)
    count1 = np.sum(labels == 1)
    total = count0 + count1

    class_weight = {
        0: total / (2.0 * count0) if count0 > 0 else 1.0,
        1: total / (2.0 * count1) if count1 > 0 else 1.0
    }
    return count0, count1, class_weight

def build_model():
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    # Stage 1: freeze backbone
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.35)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model, base_model

def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

def evaluate_and_threshold(model, test_data):
    print("\n=== Test Set Evaluation (return_dict) ===")
    results = model.evaluate(test_data, return_dict=True)
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    # Predict probabilities
    probs = model.predict(test_data).ravel()
    y_true = test_data.classes.astype(int)

    print("\n=== Threshold Sweep (choose your cutoff) ===")
    for t in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        y_pred = (probs >= t).astype(int)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        print(f"thr={t:.2f}  acc={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}")

    # Confusion matrix at 0.50 (default)
    y_pred_05 = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_true, y_pred_05)
    tn, fp, fn, tp = cm.ravel()

    print("\n=== Confusion Matrix @ threshold=0.50 ===")
    print("TN (correct NOT_SSM):", tn)
    print("FP (NOT_SSM predicted SSM):", fp)
    print("FN (SSM missed):", fn)
    print("TP (correct SSM):", tp)

# =========================
# MAIN
# =========================
def main():
    train_data, valid_data, test_data = make_generators()

    print("\nClass indices (IMPORTANT):", train_data.class_indices)

    count0, count1, class_weight = compute_class_weights(train_data)
    print(f"Train counts -> class 0: {count0}, class 1: {count1}")
    print("Class weights:", class_weight)

    model, base_model = build_model()

    print("\n=== Stage 1 Compile (Head Only) ===")
    compile_model(model, lr=1e-3)
    print("Trainable params (Stage 1):", count_trainable_params(model))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint("best_SSM_detector.keras", monitor="val_loss", save_best_only=True)
    ]

    print("\n=== Training Stage 1: Head Only ===")
    model.fit(
        train_data,
        validation_data=valid_data,
        epochs=EPOCHS_HEAD,
        class_weight=class_weight,
        callbacks=callbacks
    )

    # =========================
    # Stage 2: REAL FINE-TUNING
    # =========================
    print("\n=== Training Stage 2: Fine-tuning (REAL) ===")

    # Unfreeze backbone
    base_model.trainable = True

    # Keep BatchNorm layers frozen for stability (common best practice)
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    # Freeze first part of EfficientNet to avoid destroying early features.
    # (Unfreeze a large top chunk)
    FREEZE_UP_TO = 200  # bigger number = freeze more; smaller = fine-tune more
    for layer in base_model.layers[:FREEZE_UP_TO]:
        layer.trainable = False

    # Re-compile with small learning rate
    compile_model(model, lr=1e-5)

    trainable_params_stage2 = count_trainable_params(model)
    print("Trainable params (Stage 2):", trainable_params_stage2)
    if trainable_params_stage2 < 50000:
        print("WARNING: Trainable params still very low. Lower FREEZE_UP_TO (e.g., 150 or 100) to fine-tune more.")

    model.fit(
        train_data,
        validation_data=valid_data,
        epochs=EPOCHS_FINETUNE,
        class_weight=class_weight,
        callbacks=callbacks
    )

    # =========================
    # Evaluate + threshold tuning
    # =========================
    evaluate_and_threshold(model, test_data)

    # Save final model
    model.save("SSM_detector_final.keras")
    print("\nSaved: best_SSM_detector.keras (best val_loss) and SSM_detector_final.keras (final)")

if __name__ == "__main__":
    main()