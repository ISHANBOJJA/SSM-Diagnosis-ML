import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image

# =========================
# CONFIG
# =========================
MODEL_PATH = "best_SSM_detector1.keras"

# Put your folder paths here:
SSM_FOLDER = r"C:\Users\nbojj\OneDrive\Desktop\GSDSEF 7th Grade\Superficial-Spreading-Melanoma"
NOT_SSM_FOLDER = r"C:\Users\nbojj\OneDrive\Desktop\GSDSEF 7th Grade\Bukan_Melanoma"

# THRESHOLD = 0.50  # try 0.40 for higher recall
THRESHOLD = 0.40

IMG_SIZE = (224, 224)
ALLOWED = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# FUNCTIONS
# =========================
def list_images(folder: str):
    files = []
    for f in os.listdir(folder):
        if f.lower().endswith(ALLOWED):
            files.append(os.path.join(folder, f))
    files.sort()
    return files

def predict_prob(img_path: str) -> float:
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    prob = float(model.predict(x, verbose=0)[0][0])  # P(SSM)
    return prob

def metrics_from_preds(y_true, y_pred):
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    acc = float((y_true == y_pred).mean())

    # Confusion matrix pieces
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return acc, precision, recall, tn, fp, fn, tp

# =========================
# LOAD FILES
# =========================
ssm_files = list_images(SSM_FOLDER)
not_ssm_files = list_images(NOT_SSM_FOLDER)

print("Model:", MODEL_PATH)
print("SSM folder:", SSM_FOLDER)
print("NOT_SSM folder:", NOT_SSM_FOLDER)
print(f"SSM images: {len(ssm_files)}")
print(f"NOT_SSM images: {len(not_ssm_files)}")
print(f"Threshold: {THRESHOLD}\n")

# =========================
# PREDICT ALL
# =========================
y_true = []
y_pred = []

# SSM = 1
for path in ssm_files:
    prob = predict_prob(path)
    pred = 1 if prob >= THRESHOLD else 0
    y_true.append(1)
    y_pred.append(pred)

# NOT_SSM = 0
for path in not_ssm_files:
    prob = predict_prob(path)
    pred = 1 if prob >= THRESHOLD else 0
    y_true.append(0)
    y_pred.append(pred)

# =========================
# RESULTS
# =========================
acc, precision, recall, tn, fp, fn, tp = metrics_from_preds(y_true, y_pred)

print("=== Results ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")

print("\n=== Confusion Matrix (threshold = %.2f) ===" % THRESHOLD)
print("TN (correct NOT_SSM):", tn)
print("FP (NOT_SSM -> predicted SSM):", fp)
print("FN (SSM missed):", fn)
print("TP (correct SSM):", tp)

# =========================
# OPTIONAL: THRESHOLD SWEEP
# =========================
print("\n=== Threshold Sweep ===")
for t in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    yp = []
    # Recompute preds using saved probabilities (faster would be to cache probs,
    # but this is simplest and matches your original style)
    # If you want faster, ask and I'll add caching.
    for path in ssm_files:
        prob = predict_prob(path)
        yp.append(1 if prob >= t else 0)
    for path in not_ssm_files:
        prob = predict_prob(path)
        yp.append(1 if prob >= t else 0)

    a, p, r, _, _, _, _ = metrics_from_preds(y_true, yp)
    print(f"thr={t:.2f}  acc={a:.3f}  precision={p:.3f}  recall={r:.3f}")
