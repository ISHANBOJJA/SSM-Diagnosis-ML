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

# =========================
# CONFIG
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_HEAD = 8          # train only the new top layers first
EPOCHS_FINETUNE = 8      # then fine-tune a few EfficientNet layers
BASE_DIR = "melanoma-new-4_sorted"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

# =========================
# DATA GENERATORS (EfficientNet correct preprocessing)
# =========================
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
    class_mode="binary"
)

valid_data = valid_gen.flow_from_directory(
    VALID_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# =========================
# LABEL CHECK + CLASS WEIGHTS
# =========================
print("\nClass indices (IMPORTANT):", train_data.class_indices)

# Compute class weights to handle imbalance
labels = train_data.classes  # 0/1 labels for each training image
count0 = np.sum(labels == 0)
count1 = np.sum(labels == 1)
total = count0 + count1

print(f"Train counts -> class 0: {count0}, class 1: {count1}")

class_weight = {
    0: total / (2.0 * count0) if count0 > 0 else 1.0,
    1: total / (2.0 * count1) if count1 > 0 else 1.0
}
print("Class weights:", class_weight, "\n")

# =========================
# MODEL (Transfer Learning)
# =========================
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

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint("best_SSM_detector.keras", monitor="val_loss", save_best_only=True)
]

# =========================
# TRAIN STAGE 1 (head)
# =========================
print("=== Training Stage 1: Head Only ===")
history1 = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=EPOCHS_HEAD,
    class_weight=class_weight,
    callbacks=callbacks
)

# =========================
# TRAIN STAGE 2 (fine-tune last layers)
# =========================
print("\n=== Training Stage 2: Fine-tuning ===")

base_model.trainable = True

# Unfreeze only the last N layers (keeps training stable)
N_UNFREEZE = 30
for layer in base_model.layers[:-N_UNFREEZE]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),  # tiny LR for fine-tuning
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

history2 = model.fit(
    train_data,
    validation_data=valid_data,
    epochs=EPOCHS_FINETUNE,
    class_weight=class_weight,
    callbacks=callbacks
)

# =========================
# EVALUATE ON TEST SET
# =========================
print("\n=== Test Set Evaluation ===")
test_results = model.evaluate(test_data)
for name, val in zip(model.metrics_names, test_results):
    print(f"{name}: {val:.4f}")

# =========================
# SAVE FINAL MODEL
# =========================
model.save("SSM_detector_final.keras")
print("\nSaved: best_SSM_detector.keras (best val_loss) and SSM_detector_final.keras (final)")