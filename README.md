---

# ✋ Sign Language Interpreter (ASL)

A **Machine Learning based Sign Language Interpreter** that detects and translates **American Sign Language (ASL) alphabets (A–Z)** into text in real-time using computer vision.

The system uses **MediaPipe hand tracking** to extract hand landmarks and a **Random Forest Classifier** trained on a custom dataset to recognize gestures accurately.

---

## 🚀 Features

• Recognizes **26 ASL alphabets (A–Z)**
• **Real-time gesture detection** using webcam
• **MediaPipe Tasks API** compatible with recent MediaPipe builds
• **Prediction stabilization** (majority vote + consecutive frames)
• **Confidence threshold** with `Unknown` output for uncertain frames
• **Temporal recognition for J and Z** using fingertip trajectories
• **Confusion matrix / per-class report** from the existing model
• **Custom dataset collection pipeline**
• Lightweight and runs on **CPU without GPU**

---

## 🧠 Tech Stack

* **Python**
* **OpenCV**
* **MediaPipe**
* **Scikit-learn**
* **NumPy**
* **Random Forest Classifier**

---

## 📂 Project Structure

```
Sign-Language-ASL
│
├── main.py                # Real-time ASL recognition (entry point)
├── camera.py              # Webcam handling and cleanup
├── hand_detector.py       # MediaPipe Tasks detection with legacy fallback
├── predictor.py           # Model, 42-feature extraction and confidence
├── augmentation.py        # Rotation / scale / noise shared by dataset and training
├── stabilizer.py          # Landmark smoothing + prediction stabilization
├── dynamic_gestures.py    # Temporal J / Z trajectory recognition
├── evaluate_model.py      # Confusion matrix, no retraining
├── test_asl.py            # Unit tests (stdlib unittest)
├── inference_classifier.py# Backward-compatible entry point
├── collect_imgs.py        # Collect gesture images using webcam
├── create_dataset.py      # Convert collected images to training dataset
├── train_classifier.py    # Train Random Forest model (manual only)
│
├── model.p                # Original trained Random Forest (untouched)
├── model_v2.p             # v2 model, 63 features x/y/z (manual training only)
├── data.pickle            # Original processed dataset (untouched)
├── data_v2.pickle         # 63 features + sessions + original/augmented flags
├── hand_landmarker.task   # MediaPipe Tasks hand detection model
├── asl.jpg                # ASL reference chart
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

A **custom dataset** was created for this project.

* **26 Classes (A–Z)**
* **~200 frames collected per alphabet**
* Captured using **webcam**
* Hand landmarks extracted using **MediaPipe**

The dataset was converted into numerical feature vectors before training the model.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Palak1703/Sign-Language-ASL.git
cd Sign-Language-ASL
```

Create and activate a virtual environment:

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```batch
python -m venv .venv
.\.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The installed MediaPipe build exposes the Tasks API only. The required
`hand_landmarker.task` file is already present in the project folder.
If you need to fetch it again:

```powershell
curl.exe -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## 📸 Step 1: Collect Gesture Images

Run the script to collect gesture images.

```bash
python collect_imgs.py --session s1
python collect_imgs.py --session s2
python collect_imgs.py --session s2 --letters A B C --count 200
```

Capture **200 images per session and letter** into `data/<0-25>/<session>_<n>.jpg`.
Existing files are never overwritten. Collect `s1` close to the camera and `s2`
farther away with a different angle; old unprefixed images count as session `s0`.

---

## 🗂 Step 2: Create Dataset

Convert collected images into a structured dataset.

```bash
python create_dataset.py
```

This generates `data_v2.pickle` with 63 features `(x,y,z)` per landmark,
originals plus horizontal mirror, ±15° pixel-space rotation and light Gaussian
noise (sigma 0.003). The session and original/augmented flags are preserved,
and exact duplicates are removed. `data.pickle` is left untouched.

---

## 🤖 Step 3: Train the Model

Train the **Random Forest classifier v2** manually.

```bash
python train_classifier.py
```

This generates `model_v2.p` (`{"model": model}`) and never overwrites
`model.p`. The test set is the last session; if only one session exists, the
split uses contiguous 20-frame blocks. Test augmentation is disabled: only
originals are evaluated. `RandomForestClassifier(n_estimators=300,
random_state=42)` is used. Accuracy, A-Z report and the ten most confused pairs
are printed.

`predictor.py` loads **only** `model_v2.p` and requires 63 features.

---

## 🎥 Step 4: Run Real-Time Interpreter

Run the gesture recognition system:

```bash
python main.py
```

`python inference_classifier.py` remains available and calls the same entry point.

The webcam starts automatically. The overlay shows the landmarks, hand box,
predicted letter, confidence bar, margin, FPS, MediaPipe backend and the last
letters. Press **Q** to quit and release the camera.

Useful options:

```bash
python main.py --camera 1
python main.py --duration 5
python main.py --confidence 0.75 --margin 0.2
```

The model is never retrained by `main.py`, `inference_classifier.py` or
`evaluate_model.py`. `train_classifier.py` stays a manual-only script.

Static letters use the 42-value min-normalized landmark vector, landmark
smoothing, a top1/top2 confidence test and majority stabilization. Dynamic J
and Z are detected separately from pinky/index trajectories and only when the
static classifier supplies a J/Z hint; their recognition is implemented and
covered by synthetic-trajectory unit tests.

---

## 🔍 How It Works

1️⃣ **OpenCV** captures webcam frames
2️⃣ **MediaPipe Tasks HandLandmarker** detects 21 hand landmarks
3️⃣ Landmarks (x,y,z) are smoothed and converted to the same 63-value vector used for training
4️⃣ **Random Forest Classifier** from `model_v2.p` predicts a letter, probability and margin
5️⃣ A letter enters the sentence after 20 stable confident frames, then a 15-frame cooldown
6️⃣ Index/pinky trajectories can override the static result with temporal **Z** / **J**
7️⃣ Letter, confidence, progress bar, FPS, backend, history and sentence are drawn on screen

---

## 🧪 Tests and per-class evaluation

Run the unit tests:

```bash
python -m unittest test_asl.py -v
```

Print the confusion matrix and per-class precision/recall/F1 from the existing
model and `data.pickle` (no training):

```bash
python evaluate_model.py
python evaluate_model.py --holdout
```

---

## 📈 Model

Algorithm used:

**Random Forest Classifier**

Why Random Forest?

• Works well with small datasets
• Handles non-linear relationships
• Fast training and inference
• Good accuracy for gesture classification

---

## 🔮 Future Improvements

• Add **word and sentence detection**
• Improve accuracy with **deep learning models (CNN / LSTM)**
• Add **speech output from predicted text**
• Calibrate J/Z trajectory thresholds on real recorded dynamic samples

---

## 📜 License

This project is licensed under the **MIT License**.

---

## 👩‍💻 Author

**Palak**

If you like this project, consider **⭐ starring the repository**.

---
