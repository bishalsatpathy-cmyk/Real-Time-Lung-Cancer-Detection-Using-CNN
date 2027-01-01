"""
Real-Time Lung Cancer Detection — Quick Prediction Script
Usage: python predict.py --image path/to/ct_scan.jpg

Authors: Bishal Kumar Satpathy
Rajendra University | 2023-2026
"""

import argparse
import numpy as np
import tensorflow as tf
from utils.preprocessing import preprocess_image

CLASS_NAMES  = ["Benign", "Malignant"]
MODEL_PATH   = "model/best_model.keras"


def predict(image_path: str, model_path: str = MODEL_PATH) -> dict:
    # Load model
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        return {"error": f"Could not load model: {e}"}

    # Preprocess
    img = preprocess_image(image_path)

    # Infer
    probs = model.predict(img, verbose=0)[0]
    idx   = int(np.argmax(probs))

    return {
        "prediction":     CLASS_NAMES[idx],
        "confidence":     f"{probs[idx]*100:.2f}%",
        "benign_prob":    f"{probs[0]*100:.2f}%",
        "malignant_prob": f"{probs[1]*100:.2f}%",
        "risk":           "HIGH" if probs[1] >= 0.7 else
                          "MODERATE" if probs[1] >= 0.4 else "LOW"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True,
                        help="Path to CT scan image")
    parser.add_argument("--model", default=MODEL_PATH,
                        help="Path to trained model")
    args = parser.parse_args()

    result = predict(args.image, args.model)

    print("\n" + "="*45)
    print("  LUNG CANCER DETECTION RESULT")
    print("="*45)
    for k, v in result.items():
        print(f"  {k:<18}: {v}")
    print("="*45 + "\n")
