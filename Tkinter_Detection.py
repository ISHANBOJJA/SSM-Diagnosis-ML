import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image
import os
import sys
import io
from PIL import Image, ImageTk

# =========================
# CONFIG (defaults for GUI)
# =========================
DEFAULT_MODEL_PATH = "best_SSM_detector1.keras"
DEFAULT_THRESHOLD = 0.50  # changed from 0.40 to 0.50
IMG_SIZE = (224, 224)

# Cache model so you don't reload every click
_loaded_model = None
_loaded_model_path = None

# store last result for Diagnose button
last_prob = None
last_pred = None
last_threshold = None
last_img_path = None


def load_model_cached(model_path: str):
    global _loaded_model, _loaded_model_path
    if _loaded_model is None or _loaded_model_path != model_path:
        _loaded_model = tf.keras.models.load_model(model_path)
        _loaded_model_path = model_path
    return _loaded_model


def run_detection(model_path: str, img_path: str, threshold: float) -> str:
    """
    Runs your detector and returns everything it would have printed.
    DOES NOT change your detection logic (load -> preprocess -> predict -> threshold -> print).
    """
    global last_prob, last_pred, last_threshold, last_img_path

    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf

    try:
        # =========================
        # LOAD MODEL
        # =========================
        model = load_model_cached(model_path)

        # =========================
        # LOAD + PREPROCESS IMAGE
        # =========================
        img = image.load_img(img_path, target_size=IMG_SIZE)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        # =========================
        # PREDICT
        # =========================
        prob = float(model.predict(x, verbose=0)[0][0])  # probability of class 1 (SSM)
        pred = 1 if prob >= threshold else 0

        # save for Diagnose button
        last_prob = prob
        last_pred = pred
        last_threshold = threshold
        last_img_path = img_path

        print(f"Image: {img_path}")
        print(f"SSM probability: {prob:.4f}")
        print(f"Threshold: {threshold}")

        if pred == 1:
            print("Prediction: Superficial-Spreading-Melanoma (SSM)")
            print("Recommend consulting a medical professional for further evaluation.")
        else:
            print("Prediction: NOT_SSM")

    finally:
        sys.stdout = old_stdout

    return buf.getvalue()


# =========================
# GUI STYLING
# =========================
COLOR_BG = "#f0f4f8"
COLOR_PRIMARY = "#2c3e50"
COLOR_SECONDARY = "#3498db"
COLOR_ACCENT = "#27ae60"
COLOR_DANGER = "#e74c3c"
COLOR_WARNING = "#f39c12"
COLOR_FRAME = "#ffffff"
COLOR_TEXT = "#2c3e50"

# -------------------------
# Tkinter GUI
# -------------------------
root = tk.Tk()
root.title("SSM Detector - Medical Imaging Analysis")
root.configure(bg=COLOR_BG)
root.geometry("1000x750")
root.resizable(True, True)

# Configure style
style = ttk.Style()
style.theme_use('clam')

# Custom button styles
style.configure('Primary.TButton', 
                font=('Segoe UI', 10, 'bold'),
                padding=10,
                background=COLOR_SECONDARY,
                foreground='white')
style.map('Primary.TButton',
          background=[('active', '#2980b9')])

style.configure('Success.TButton',
                font=('Segoe UI', 10, 'bold'),
                padding=10,
                background=COLOR_ACCENT,
                foreground='white')
style.map('Success.TButton',
          background=[('active', '#229954')])

style.configure('Danger.TButton',
                font=('Segoe UI', 10),
                padding=10,
                background=COLOR_DANGER,
                foreground='white')
style.map('Danger.TButton',
          background=[('active', '#c0392b')])

# ===========================
# HEADER SECTION
# ===========================
header_frame = tk.Frame(root, bg=COLOR_PRIMARY, height=90)
header_frame.pack(fill="x", side="top")
header_frame.pack_propagate(False)

title_label = tk.Label(
    header_frame,
    text="🔬 Superficial Spreading Melanoma Detector",
    font=("Segoe UI", 16, "bold"),
    bg=COLOR_PRIMARY,
    fg="white"
)
title_label.pack(pady=(15, 5))

subtitle_label = tk.Label(
    header_frame,
    text="Machine Learning Medical Imaging Analysis Tool",
    font=("Segoe UI", 9),
    bg=COLOR_PRIMARY,
    fg="#ecf0f1"
)
subtitle_label.pack(pady=(0, 10))

# ===========================
# MAIN CONTENT AREA
# ===========================
main_container = tk.Frame(root, bg=COLOR_BG)
main_container.pack(fill="both", expand=True, padx=20, pady=20)

# LEFT PANEL - Input Controls
left_panel = tk.Frame(main_container, bg=COLOR_FRAME, relief="solid", borderwidth=1, width=400)
left_panel.pack(side="left", fill="y", padx=(0, 10), pady=0, expand=False)
left_panel.pack_propagate(False)

controls_title = tk.Label(
    left_panel,
    text="Configuration",
    font=("Segoe UI", 14, "bold"),
    bg=COLOR_FRAME,
    fg=COLOR_PRIMARY
)
controls_title.pack(pady=(15, 10), padx=15, anchor="w")

# Model path section
model_section = tk.Frame(left_panel, bg=COLOR_FRAME)
model_section.pack(fill="x", padx=15, pady=10)

tk.Label(
    model_section,
    text="Model File (.keras)",
    font=("Segoe UI", 10, "bold"),
    bg=COLOR_FRAME,
    fg=COLOR_TEXT
).pack(anchor="w", pady=(0, 5))

model_entry_frame = tk.Frame(model_section, bg=COLOR_FRAME)
model_entry_frame.pack(fill="x")

model_var = tk.StringVar(value=DEFAULT_MODEL_PATH)
model_entry = tk.Entry(
    model_entry_frame,
    textvariable=model_var,
    font=("Segoe UI", 9),
    relief="solid",
    borderwidth=1,
    width=30
)
model_entry.pack(side="left", fill="x", expand=True, ipady=5)

def browse_model():
    path = filedialog.askopenfilename(
        title="Select model file",
        filetypes=[("Keras model", "*.keras"), ("All files", "*.*")]
    )
    if path:
        model_var.set(path)

browse_model_btn = ttk.Button(
    model_entry_frame,
    text="Browse",
    command=browse_model,
    width=10
)
browse_model_btn.pack(side="left", padx=(5, 0))

# Separator
tk.Frame(left_panel, bg="#e0e0e0", height=1).pack(fill="x", padx=15, pady=15)

# Image path section
image_section = tk.Frame(left_panel, bg=COLOR_FRAME)
image_section.pack(fill="x", padx=15, pady=10)

tk.Label(
    image_section,
    text="Image File",
    font=("Segoe UI", 10, "bold"),
    bg=COLOR_FRAME,
    fg=COLOR_TEXT
).pack(anchor="w", pady=(0, 5))

img_entry_frame = tk.Frame(image_section, bg=COLOR_FRAME)
img_entry_frame.pack(fill="x")

img_var = tk.StringVar(value="")
img_entry = tk.Entry(
    img_entry_frame,
    textvariable=img_var,
    font=("Segoe UI", 9),
    relief="solid",
    borderwidth=1,
    width=30
)
img_entry.pack(side="left", fill="x", expand=True, ipady=5)

def browse_image():
    path = filedialog.askopenfilename(
        title="Select image",
        filetypes=[
            ("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All files", "*.*")
        ]
    )
    if path:
        img_var.set(path)

browse_img_btn = ttk.Button(
    img_entry_frame,
    text="Browse",
    command=browse_image,
    width=10
)
browse_img_btn.pack(side="left", padx=(5, 0))

# Separator
tk.Frame(left_panel, bg="#e0e0e0", height=1).pack(fill="x", padx=15, pady=15)

# Threshold section
threshold_section = tk.Frame(left_panel, bg=COLOR_FRAME)
threshold_section.pack(fill="x", padx=15, pady=10)

tk.Label(
    threshold_section,
    text="Detection Threshold",
    font=("Segoe UI", 10, "bold"),
    bg=COLOR_FRAME,
    fg=COLOR_TEXT
).pack(anchor="w", pady=(0, 5))

threshold_var = tk.StringVar(value=str(DEFAULT_THRESHOLD))
threshold_entry = tk.Entry(
    threshold_section,
    textvariable=threshold_var,
    font=("Segoe UI", 9),
    relief="solid",
    borderwidth=1,
    width=15
)
threshold_entry.pack(anchor="w", ipady=5)

tk.Label(
    threshold_section,
    text="Range: 0.0 to 1.0 (default: 0.50)",
    font=("Segoe UI", 8),
    bg=COLOR_FRAME,
    fg="#7f8c8d"
).pack(anchor="w", pady=(3, 0))

# Separator
tk.Frame(left_panel, bg="#e0e0e0", height=1).pack(fill="x", padx=15, pady=15)

# Action buttons
action_frame = tk.Frame(left_panel, bg=COLOR_FRAME)
action_frame.pack(fill="x", padx=15, pady=15)


def do_run():
    clear_output()

    model_path = model_var.get().strip()
    img_path = img_var.get().strip()

    # validate files
    if not model_path:
        messagebox.showerror("Missing model", "Please choose a model (.keras) file.")
        return
    if not os.path.exists(model_path):
        messagebox.showerror("Model not found", f"Model file not found:\n{model_path}")
        return

    if not img_path:
        messagebox.showerror("Missing image", "Please choose an image file.")
        return
    if not os.path.exists(img_path):
        messagebox.showerror("Image not found", f"Image file not found:\n{img_path}")
        return

    # validate threshold
    try:
        threshold = float(threshold_var.get().strip())
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("Threshold must be between 0 and 1.")
    except Exception as e:
        messagebox.showerror("Bad threshold", f"Invalid threshold:\n{e}")
        return

    try:
        result_text = run_detection(model_path, img_path, threshold).strip()
        # print result exactly as your detector prints it
        for line in result_text.splitlines():
            write_output(line)
    except Exception as e:
        write_output(f"ERROR: {e}", "warning")
        messagebox.showerror("Detection failed", str(e))


run_btn = ttk.Button(
    action_frame,
    text="▶ Run Detection",
    command=do_run,
    style='Primary.TButton'
)
run_btn.pack(fill="x", pady=(0, 8))


def diagnose():
    if last_pred is None:
        messagebox.showwarning("No diagnosis", "Run detection first.")
        return

    write_output("═" * 60, "separator")
    write_output("FINAL DIAGNOSIS", "diagnosis_header")
    write_output("═" * 60, "separator")
    write_output("")
    
    # Embed the image
    if last_img_path and os.path.exists(last_img_path):
        embed_image(last_img_path, max_width=400, max_height=400)
        write_output("")
    
    if last_img_path:
        write_output(f"SSM Probability: {last_prob:.4f}", "info")
    write_output(f"Threshold Used: {last_threshold}", "info")
    write_output("")

    if last_pred == 1:
        write_output("⚠ DIAGNOSIS: Superficial-Spreading-Melanoma (SSM)", "diagnosis_ssm")
        write_output("")
        write_output("⚕ Action Required: Seek professional medical evaluation.", "warning")
    else:
        write_output("✓ DIAGNOSIS: NOT_SSM", "diagnosis_not_ssm")


diagnose_btn = ttk.Button(
    action_frame,
    text="📋 Show Diagnosis",
    command=diagnose,
    style='Success.TButton'
)
diagnose_btn.pack(fill="x", pady=(0, 8))


def clear_output():
    output.config(state="normal")
    output.delete("1.0", tk.END)
    output.config(state="disabled")
    # Clear image references
    if hasattr(output, 'images'):
        output.images.clear()


clear_btn = ttk.Button(
    action_frame,
    text="🗑 Clear Output",
    command=clear_output,
    style='Danger.TButton'
)
clear_btn.pack(fill="x")

# RIGHT PANEL - Output Area
right_panel = tk.Frame(main_container, bg=COLOR_FRAME, relief="solid", borderwidth=1)
right_panel.pack(side="right", fill="both", expand=True, padx=0, pady=0)

output_title = tk.Label(
    right_panel,
    text="Analysis Results",
    font=("Segoe UI", 14, "bold"),
    bg=COLOR_FRAME,
    fg=COLOR_PRIMARY
)
output_title.pack(pady=(15, 10), padx=15, anchor="w")

# Output text widget with scrollbar
output_container = tk.Frame(right_panel, bg=COLOR_FRAME)
output_container.pack(fill="both", expand=True, padx=15, pady=(0, 15))

output_scrollbar = tk.Scrollbar(output_container)
output_scrollbar.pack(side="right", fill="y")

output = tk.Text(
    output_container,
    wrap="word",
    state="disabled",
    font=("Consolas", 10),
    bg="#fafafa",
    fg=COLOR_TEXT,
    relief="solid",
    borderwidth=1,
    padx=10,
    pady=10,
    yscrollcommand=output_scrollbar.set
)
output.pack(side="left", fill="both", expand=True)
output_scrollbar.config(command=output.yview)

# ---- TEXT STYLES ----
output.tag_configure("diagnosis_ssm", foreground="#e74c3c", font=("Segoe UI", 13, "bold"))
output.tag_configure("diagnosis_not_ssm", foreground="#27ae60", font=("Segoe UI", 13, "bold"))
output.tag_configure("diagnosis_header", foreground="#2c3e50", font=("Segoe UI", 14, "bold"), justify="center")
output.tag_configure("warning", foreground="#f39c12", font=("Segoe UI", 11, "bold"))
output.tag_configure("info", foreground="#3498db", font=("Segoe UI", 10))
output.tag_configure("separator", foreground="#95a5a6", font=("Consolas", 8))
output.tag_configure("center", justify="center")


def write_output(text: str, tag: str | None = None):
    output.config(state="normal")
    if tag:
        output.insert(tk.END, text + "\n", tag)
    else:
        output.insert(tk.END, text + "\n")
    output.config(state="disabled")
    output.see(tk.END)


def embed_image(img_path: str, max_width: int = 300, max_height: int = 300):
    """Embed an image into the text widget"""
    try:
        # Load and resize image
        img = Image.open(img_path)
        
        # Calculate resize ratio to fit within max dimensions
        width_ratio = max_width / img.width
        height_ratio = max_height / img.height
        ratio = min(width_ratio, height_ratio, 1.0)  # Don't upscale
        
        new_width = int(img.width * ratio)
        new_height = int(img.height * ratio)
        
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img_resized)
        
        # Insert image into text widget
        output.config(state="normal")
        output.image_create(tk.END, image=photo)
        output.insert(tk.END, "\n")
        output.config(state="disabled")
        
        # Keep a reference to prevent garbage collection
        if not hasattr(output, 'images'):
            output.images = []
        output.images.append(photo)
        
        return True
    except Exception as e:
        write_output(f"Could not load image: {e}", "warning")
        return False


# Status bar at bottom
status_bar = tk.Frame(root, bg=COLOR_PRIMARY, height=30)
status_bar.pack(fill="x", side="bottom")
status_bar.pack_propagate(False)

status_label = tk.Label(
    status_bar,
    text="Ready",
    font=("Segoe UI", 9),
    bg=COLOR_PRIMARY,
    fg="white",
    anchor="w"
)
status_label.pack(side="left", padx=15)

version_label = tk.Label(
    status_bar,
    text="v1.0 | Threshold: 0.50",
    font=("Segoe UI", 9),
    bg=COLOR_PRIMARY,
    fg="#95a5a6",
    anchor="e"
)
version_label.pack(side="right", padx=15)

# Print disclaimer to terminal
print("=" * 70)
print("⚠  MEDICAL DISCLAIMER")
print("=" * 70)
print("This tool is for research purposes only.")
print("Always consult qualified medical professionals for diagnosis.")
print("=" * 70)
print()

root.mainloop()
