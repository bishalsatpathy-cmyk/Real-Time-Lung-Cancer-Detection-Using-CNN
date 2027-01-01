"""
Real-Time Lung Cancer Detection Using CNN
Flask Web Application
Authors: Bishal Kumar Satpathy
Rajendra University | 2023-2026

Run: python app.py
"""

import os
import json
import uuid
import logging
import numpy as np
from datetime import datetime
from pathlib import Path

from flask import (
    Flask, request, render_template, jsonify,
    redirect, url_for, flash, send_from_directory
)
from werkzeug.utils import secure_filename

import tensorflow as tf
from utils.preprocessing import preprocess_image

# ─────────────────────────────────────────────────────────────────────────────
# APP CONFIG
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "lung_cancer_detection_secret_2026"

UPLOAD_FOLDER    = "static/uploads"
ALLOWED_EXT      = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
MODEL_PATH       = "model/best_model.keras"
CLASS_NAMES      = ["Benign", "Malignant"]
MAX_FILE_SIZE_MB = 10

app.config["UPLOAD_FOLDER"]    = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL (once at startup)
# ─────────────────────────────────────────────────────────────────────────────
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            logger.info(f"✅ Model loaded from {MODEL_PATH}")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            model = None
    else:
        logger.warning(f"⚠  Model not found at {MODEL_PATH}. "
                       f"Train first: python train.py")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return ("." in filename and
            filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT)


def predict_image(image_path: str) -> dict:
    """
    Run inference and return a rich result dict.
    """
    if model is None:
        return {
            "error": "Model not loaded. Please train the model first.",
            "success": False
        }

    # Preprocess
    img_array = preprocess_image(image_path)   # shape (1,224,224,3)

    # Inference
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    confidence    = float(predictions[predicted_idx]) * 100

    # Risk assessment
    malignant_prob = float(predictions[1]) * 100
    if malignant_prob >= 70:
        risk_level = "HIGH"
        risk_color = "#F44336"
        recommendation = ("Immediate consultation with an oncologist is "
                          "strongly recommended. Further imaging (PET/CT) "
                          "and biopsy may be required.")
    elif malignant_prob >= 40:
        risk_level = "MODERATE"
        risk_color = "#FF9800"
        recommendation = ("Follow-up CT scan in 3 months advised. Consult "
                          "a pulmonologist for further evaluation.")
    else:
        risk_level = "LOW"
        risk_color = "#4CAF50"
        recommendation = ("Continue regular annual screening. Maintain a "
                          "healthy lifestyle and avoid smoking.")

    return {
        "success":         True,
        "prediction":      CLASS_NAMES[predicted_idx],
        "confidence":      round(confidence, 2),
        "benign_prob":     round(float(predictions[0]) * 100, 2),
        "malignant_prob":  round(malignant_prob, 2),
        "risk_level":      risk_level,
        "risk_color":      risk_color,
        "recommendation":  recommendation,
        "timestamp":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_version":   "1.0.0"
    }


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Home / upload page."""
    model_ready = model is not None
    return render_template("index.html", model_ready=model_ready)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle CT scan upload and return prediction."""
    if "file" not in request.files:
        flash("No file selected.", "danger")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected.", "danger")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash(f"Invalid file type. Allowed: {', '.join(ALLOWED_EXT)}", "danger")
        return redirect(url_for("index"))

    # Save with unique name
    ext       = file.filename.rsplit(".", 1)[1].lower()
    filename  = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)
    logger.info(f"Uploaded: {save_path}")

    # Predict
    result = predict_image(save_path)
    result["image_url"] = url_for("static",
                                   filename=f"uploads/{filename}")

    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(result)

    return render_template("result.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON API endpoint for programmatic access.
    POST multipart/form-data with 'file' key.
    Returns JSON result.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file provided"}), 400

    file = request.files["file"]
    if not allowed_file(file.filename):
        return jsonify({"success": False,
                        "error": "Invalid file type"}), 400

    ext      = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    path     = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)

    result = predict_image(path)
    result["image_url"] = url_for("static",
                                   filename=f"uploads/{filename}",
                                   _external=True)
    return jsonify(result)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    })


# ─────────────────────────────────────────────────────────────────────────────
# ERROR HANDLERS
# ─────────────────────────────────────────────────────────────────────────────
@app.errorhandler(413)
def file_too_large(_):
    flash(f"File too large. Maximum size: {MAX_FILE_SIZE_MB} MB.", "danger")
    return redirect(url_for("index"))


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    logger.error(f"Server error: {e}")
    return jsonify({"error": "Internal server error"}), 500


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
