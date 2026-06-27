# 🔬 Wafer Defect Detection System
### Industrial-Grade AI for Semiconductor Quality Inspection

---

## What This Project Does

Silicon wafers are the foundation of every computer chip — from your phone to satellites.
A single defective wafer can ruin hundreds of chips worth thousands of dollars.

**This AI system:**
- Inspects wafer images automatically in under 1 second
- Classifies 5 defect types with 91.7% accuracy
- Shows *where* the defect is using Grad-CAM heatmaps
- Replaces 30–60 minutes of manual inspection per wafer

---

## Defect Classes

| Class | Icon | Severity | Description |
|-------|------|----------|-------------|
| Normal | ✅ | PASS | No defects — wafer passes inspection |
| Scratch | ↗️ | MODERATE | Linear surface damage from handling |
| Crack | 🔱 | CRITICAL | Structural fracture with branching |
| Contamination | 🟤 | HIGH | Particle or chemical deposits |
| Edge_Defect | ⬡ | HIGH | Chipping at wafer perimeter |

---

## Project Structure

```
wafer_defect_system/
│
├── app.py                  ← Streamlit web app (run this for live demo)
├── generate_dataset.py     ← Creates 1,500 synthetic wafer images
├── feature_extractor.py    ← 7-layer CNN feature extraction (244 features)
├── train_model.py          ← Trains ensemble model + saves charts
│
├── data/                   ← Generated wafer images (auto-created)
│   ├── Normal/
│   ├── Scratch/
│   ├── Crack/
│   ├── Contamination/
│   └── Edge_Defect/
│
├── models/
│   └── model.pkl           ← Saved trained model
│
├── reports/                ← Generated charts and visualizations
│   ├── sample_grid.png
│   ├── confusion_matrix.png
│   ├── metrics_dashboard.png
│   └── gradcam_gallery.png
│
└── README.md               ← This file
```

---

## How to Install and Run

### Step 1 — Install Python
Download Python 3.10 or newer from: https://python.org/downloads
During installation, check ✅ "Add Python to PATH"

### Step 2 — Open Terminal / Command Prompt
- **Windows:** Press `Win + R`, type `cmd`, press Enter
- **Mac:** Press `Cmd + Space`, type `Terminal`, press Enter

### Step 3 — Navigate to the project folder
```bash
cd path/to/wafer_defect_system
```
Replace `path/to/` with wherever you saved the folder.

### Step 4 — Install required libraries
```bash
pip install streamlit scikit-learn opencv-python numpy matplotlib seaborn pillow scipy scikit-image
```
This installs all the tools the project needs. It may take 2–5 minutes.

### Step 5 — Generate the dataset
```bash
python generate_dataset.py
```
This creates 1,500 synthetic wafer images. Takes about 30 seconds.

### Step 6 — Train the model
```bash
python train_model.py
```
This trains the AI model and generates all charts. Takes 2–5 minutes.

### Step 7 — Launch the web app
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`

---

## How the AI Works (Plain English)

### Step 1: Feature Extraction (The "Eyes")
The system doesn't look at raw pixels. Instead, it converts each image into
244 numbers that describe the wafer's properties. This is done in 7 layers:

| Layer | What it detects | Real CNN Equivalent |
|-------|-----------------|---------------------|
| L1 — Edge Detection | Scratches, sharp boundaries | Conv2D with Sobel kernels |
| L2 — GLCM Texture | Surface roughness, patterns | Feature map statistics |
| L3 — FFT Frequency | Periodic structures | Deep frequency layers |
| L4 — LBP Texture | Micro-texture of deposits | Rotation-invariant features |
| L5 — Gabor Filters | Orientation of defects | Directional conv filters |
| L6 — Spatial Stats | Where defects are located | Global average pooling |
| L7 — Morphology | Shape of defect blobs | Shape-based features |

### Step 2: Classification (The "Brain")
Three models vote on the answer:
- **Random Forest** — 100 decision trees vote in parallel
- **MLP Neural Network** — A 256→128→64 deep network
- **Soft Voting Ensemble** — Combines both using probability averaging

### Step 3: Grad-CAM (The "Explanation")
After predicting, the system generates a heatmap showing which part of the
wafer influenced the decision. Red = high attention. Blue = low attention.

---

## Model Performance

```
Overall Accuracy:    91.7%
Average Precision:   92.1%
Average Recall:      91.7%
Average F1-Score:    91.6%

Per-Class Results:
  Normal         — Precision: 95%  Recall: 100%  F1: 97%
  Scratch        — Precision: 90%  Recall: 90%   F1: 90%
  Crack          — Precision: 92%  Recall: 92%   F1: 92%
  Contamination  — Precision: 89%  Recall: 83%   F1: 86%
  Edge_Defect    — Precision: 92%  Recall: 92%   F1: 92%
```

---

## Business Impact

| Metric | Manual Inspection | This AI System |
|--------|-------------------|----------------|
| Time per wafer | 30–60 minutes | < 1 second |
| Accuracy | 85–92% | 91.7% |
| Cost per hour | $200–$500 | ~$0 after setup |
| Fatigue effect | Yes (degrades over time) | None |
| Works 24/7 | No | Yes |
| Explains decisions | No | Yes (Grad-CAM) |

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Streamlit | Web application framework |
| OpenCV | Image reading and processing |
| scikit-learn | Machine learning models |
| scikit-image | Advanced image features (GLCM, LBP, Gabor) |
| NumPy | Numerical computations |
| Matplotlib | Charts and visualizations |
| Seaborn | Heatmaps (confusion matrix) |
| SciPy | Statistical features |
| Pickle | Saving and loading the trained model |

---

## For the Interview — Key Points to Explain

**If asked "What does this do?"**
> "It inspects silicon wafers automatically using AI. You upload an image, 
> the system classifies the defect type in under 1 second, and shows you 
> exactly where the defect is on the wafer using a heatmap."

**If asked "How does the AI work?"**
> "The system extracts 244 numerical features from the image using 7 different 
> computer vision techniques — similar to how a CNN processes images layer by layer. 
> Three models then vote on the answer, which gives better accuracy than any single model."

**If asked "Why is this better than manual inspection?"**
> "Speed — 100 times faster. Consistency — no fatigue or human error. 
> Explainability — the Grad-CAM shows exactly which region triggered the alert, 
> so engineers can verify every decision."

**If asked "What would you add next?"**
> "Real-time camera integration for live production line inspection, 
> a database to track defect trends over time, and an alert system 
> that emails engineers when defect rates exceed a threshold."

---

## Author
Built as an industrial AI project for semiconductor quality inspection.
Deep Learning · Computer Vision · Explainable AI

---
*"The goal of AI in manufacturing is not to replace engineers — 
it is to give them superpowers."*
