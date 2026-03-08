# INSIGHT-BRAIN: Interpretable Neural Systems for Brain Tumor Classification

**INSIGHT-BRAIN** is a deep learning framework for multiclass brain tumor classification using MRI images. This project combines state-of-the-art CNN architectures with Explainable AI (XAI) techniques to provide both high predictive performance and interpretable model decisions.

---

##  Project Overview

Brain tumor diagnosis from MRI scans requires high accuracy and clinical transparency. This pipeline:
* **Classifies** MRI scans into four distinct categories.
* **Leverages Transfer Learning** with pretrained CNN architectures.
* **Optimizes Robustness** through an ensemble learning approach.
* **Provides Interpretability** using Grad-CAM and LIME to visualize decision-making.

---

##  Dataset

The model was trained on **7,000+ MRI scans** across four classes:
1.  **Glioma Tumor**
2.  **Meningioma Tumor**
3.  **Pituitary Tumor**
4.  **No Tumor**

**Source:** [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

---

##  Methodology

### 1. Image Preprocessing
* **Contour Detection:** For brain region extraction.
* **Bilateral Filtering:** For noise reduction while preserving edges.
* **Color Mapping:** For feature enhancement.
* **Resizing:** Standardized to $224 \times 224$ pixels.

### 2. Deep Learning Models
The framework utilizes transfer learning with three primary architectures:
* **Xception**
* **InceptionV3**
* **EfficientNetB0**

### 3. Ensemble Learning
Predictions are combined using **weighted averaging** based on validation accuracy, ensuring the most reliable models have a higher influence on the final diagnosis.

### 4. Explainable AI (XAI)
* **Grad-CAM:** Generates heatmaps highlighting regions influencing the CNN's decision.
* **LIME:** Provides local explanations by perturbing input regions to identify "super-pixels" relevant to the class.

---

##  Evaluation & Results

### Performance Metrics
The system is evaluated using Accuracy, Precision, Recall, F1-score, and ROC-AUC.
* **Accuracy:** The ensemble model achieved **~99%** multiclass accuracy.
* **Robustness:** Demonstrated superior stability compared to individual models.

### XAI Metrics
Interpretability is verified through:
* **Fidelity:** How well the explanation matches the model's logic.
* **Stability:** Consistency of explanations across similar inputs.
* **Consistency:** Alignment between different XAI methods.

---

##  Project Structure
```
Brain-Tumor-Classification-and-X-AI/
│
├── preprocessing/       # MRI cleaning and enhancement
│   └── preprocess.py   
│
├── models/              # Training and ensemble logic
│   └── train_models.py 
│
├── evaluation/          # Metrics and confusion matrices
│   └── performance_report.py 
│
├── xai/                 # Interpretability scripts
│   ├── lime_analysis.py 
│   └── gradcam_analysis.py 
│
├── main.ipynb
├── results/             # Output images
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```
Getting Started
1. Clone the Repository
```bash
git clone [https://github.com/your-username/Brain-Tumor-Classification-and-X-AI.git](https://github.com/your-username/Brain-Tumor-Classification-and-X-AI.git)
cd Brain-Tumor-Classification-and-X-AI
```
2. Install Dependencies
```bash
pip install -r requirements.txt
```
3. Running the Pipeline

Step 1: Train Models
```bash
python models/train_models.py
```

Step 2: Generate Performance Reports
```bash
python evaluation/performance_report.py
```
Step 3: Run XAI Analysis

# For LIME explanations
```bash
python xai/lime_analysis.py
```
# For Grad-CAM heatmaps
```bash
python xai/gradcam_analysis.py
```

Research Context

This project contributed to the following research work:

    INSIGHT-BRAIN: Interpretable Neural Systems using Grad-CAM, SHAP, and LIME in Human-Centered Brain Tumor Imaging. Presented at IHCI Conference, Jaipur (2025).