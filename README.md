# 🫁 Real-Time Lung Cancer Detection Using CNN

**Authors:** Bishal Kumar Satpathy 
**Academic Year:** 2023–2026

---

## 📁 Project Structure

```
lung_cancer_detection/
│
├── app.py                          ← Flask web application (RUN THIS LAST)
├── train.py                        ← Training script (RUN THIS SECOND)
├── predict.py                      ← Quick CLI prediction
├── requirements.txt                ← All Python dependencies
│
├── model/
│   ├── cnn_model.py                ← CNN architecture definition
│   └── best_model.keras            ← Saved model (created after training)
│
├── utils/
│   └── preprocessing.py            ← Image preprocessing pipeline
│
├── templates/
│   ├── index.html                  ← Upload page
│   ├── result.html                 ← Result/report page
│   └── about.html                  ← About page
│
├── static/
│   └── uploads/                    ← Uploaded CT scan images
│
├── notebooks/
│   └── Lung_Cancer_Detection_CNN.ipynb   ← Google Colab notebook
│
└── dataset/                        ← (YOU CREATE THIS)
    ├── benign/                     ← Benign CT scan images
    └── malignant/                  ← Malignant CT scan images
```

---

## 🚀 COMPLETE SETUP GUIDE (Step by Step)

### STEP 1 — Install Python

1. Download Python 3.10 from https://www.python.org/downloads/
2. During install, ✅ **check "Add Python to PATH"**
3. Verify: open Command Prompt → `python --version`

---

### STEP 2 — Download the Dataset

**Dataset:** IQ-OTH/NCCD Lung Cancer Dataset (from Kaggle)

1. Go to: https://www.kaggle.com/datasets/adityamahimkar/iqothnccd-lung-cancer-dataset
2. Click **Download**
3. Extract the ZIP
4. Inside your project folder, create this structure:
   ```
   dataset/
       benign/        ← copy all benign CT images here
       malignant/     ← copy all malignant CT images here
   ```

> **Alternative dataset:** https://www.kaggle.com/datasets/ymirsky/lung-cancer-ct-scans

---

### STEP 3 — Set Up the Project

Open **Command Prompt** (Windows) or **Terminal** (Mac/Linux):

```bash
# 1. Navigate to your project folder
cd C:\Users\Noblesse\lung_cancer_detection

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 4. Install all dependencies
pip install -r requirements.txt
```

> ⚠️ **GPU Users (recommended for faster training):**  
> Install GPU version: `pip install tensorflow[and-cuda]`

---

### STEP 4 — Train the Model

```bash
# Make sure you are in the project folder with venv activated

# Option A: Train Custom CNN (default, recommended)
python train.py

# Option B: Train with VGG16 Transfer Learning (higher accuracy)
python train.py --model vgg16

# Option C: Custom dataset path
python train.py --data_dir path/to/your/dataset

# Option D: ResNet50
python train.py --model resnet50
```

**What this does:**
- Loads and preprocesses all CT images
- Trains for up to 50 epochs with early stopping
- Saves best model to `model/best_model.keras`
- Saves accuracy/loss graphs and confusion matrix to `results/`

**Training time:** ~30–60 min (CPU) · ~5–10 min (GPU)

---

### STEP 5 — Run the Web Application

```bash
python app.py
```

Then open your browser and go to: **http://localhost:5000**

You will see the web interface where you can upload CT scan images and get predictions!

---

### STEP 6 (Optional) — Quick CLI Prediction

```bash
python predict.py --image path/to/ct_scan.jpg
```

---

## 🧪 Training on Google Colab (Recommended — FREE GPU)

Use Colab for faster training using a free T4 GPU:

1. Go to: https://colab.research.google.com
2. Click **File → Upload notebook**
3. Upload `notebooks/Lung_Cancer_Detection_CNN.ipynb`
4. Click **Runtime → Change runtime type → GPU (T4)**
5. Run all cells top to bottom
6. The last cell downloads `lung_cancer_cnn_final.keras`
7. Copy this file to your local `model/best_model.keras`
8. Then run `python app.py` on your PC

---

## ⚙️ Configuration

You can change these settings at the top of `train.py`:

| Variable       | Default | Description                   |
|---------------|---------|-------------------------------|
| `BATCH_SIZE`  | 32      | Images per training batch     |
| `EPOCHS`      | 50      | Max training epochs           |
| `LEARNING_RATE` | 0.0001 | Adam optimizer LR            |
| `IMG_SIZE`    | 224     | Input image size (px)         |

---

## 🌐 Web Application — Pages

| URL           | Description                             |
|--------------|-----------------------------------------|
| `/`          | Home — upload CT scan image             |
| `/predict`   | POST — runs prediction, shows report    |
| `/about`     | Project and team information            |
| `/api/predict` | JSON API endpoint for developers      |
| `/health`    | Server health check                     |

---

## 📊 Model Architecture

```
Input (224×224×3)
       │
  ┌────▼────────────────────────────────────┐
  │  Block 1: Conv32 → BN → Conv32 → BN     │
  │           MaxPool → Dropout(0.25)        │
  ├─────────────────────────────────────────┤
  │  Block 2: Conv64 → BN → Conv64 → BN     │
  │           MaxPool → Dropout(0.25)        │
  ├─────────────────────────────────────────┤
  │  Block 3: Conv128→ BN → Conv128→ BN     │
  │           MaxPool → Dropout(0.30)        │
  ├─────────────────────────────────────────┤
  │  Block 4: Conv256→ BN → Conv256→ BN     │
  │           MaxPool → Dropout(0.40)        │
  ├─────────────────────────────────────────┤
  │  Head:    Flatten → Dense(512) → BN     │
  │           Dropout(0.50) → Dense(2)       │
  └────▼────────────────────────────────────┘
       │
  Softmax → [Benign, Malignant]
```

---

## 📦 Dependencies

| Library         | Purpose                         |
|----------------|----------------------------------|
| TensorFlow/Keras | CNN model training & inference |
| OpenCV          | Image preprocessing             |
| Flask           | Web application                 |
| NumPy           | Numerical operations            |
| Scikit-learn    | Metrics & evaluation            |
| Matplotlib      | Training plots                  |
| Seaborn         | Confusion matrix heatmap        |
| Pillow          | Image loading                   |

---

## ❓ Troubleshooting

**"Model not found" on web app:**
→ Run `python train.py` first

**"No module named tensorflow":**
→ Activate venv: `venv\Scripts\activate` then `pip install -r requirements.txt`

**Low accuracy during training:**
→ Try transfer learning: `python train.py --model vgg16`
→ Ensure dataset has ≥100 images per class

**Flask port in use:**
→ Change port in `app.py`: `app.run(port=5001)`

**Training too slow:**
→ Use Google Colab with GPU (see Step 6)

---

## 📝 Academic Disclaimer

This project is developed for academic research purposes. It does not constitute medical advice and must not replace professional medical diagnosis.

---

*Rajendra University — Computer Science Department —  Project 2026*
