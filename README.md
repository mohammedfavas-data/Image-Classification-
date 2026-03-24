# 🍎 Fruit Image Classification using SVM

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/Image%20Processing-skimage-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A machine learning project that classifies fruit images into **4 categories** — Apple, Cherry, Mango, and Strawberries — using a **Support Vector Machine (SVM)** trained on raw pixel features. This project covers the complete ML pipeline: data loading, image preprocessing, feature extraction, model training, and evaluation.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Methodology](#-methodology)
- [Results](#-results)
- [How to Run](#-how-to-run)
- [Limitations & Future Work](#-limitations--future-work)
- [Author](#-author)

---

## 🔍 Overview

This project tackles a **multi-class image classification** problem using classical machine learning. Images of four fruit types are loaded, resized to a uniform shape, flattened into 1D feature vectors, and fed into a Support Vector Classifier (SVC). The goal is to explore how well a traditional ML approach handles raw image data without deep learning.

---

## 📦 Dataset

| Class        | Training Samples |
|--------------|-----------------|
| 🍎 Apple       | 230             |
| 🍒 Cherry      | 230             |
| 🥭 Mango       | 231             |
| 🍓 Strawberries | 230            |
| **Total**    | **921**         |

- **Source:** Local dataset organized in class-wise folders under `MY_data/train/`
- **Format:** RGB images of varying sizes (e.g., 225×225, 210×210, 174×290)
- **Train/Test Split:** 80% train / 20% test

> Dataset used from [Kaggle Fruits Dataset](https://www.kaggle.com/) — place it under `data/MY_data/train/` following the folder structure below.

---

## 📁 Project Structure

```
fruit-image-classification/
│
├── Image_Classification_Project.ipynb   # Main notebook
├── README.md                            # Project documentation
├── requirements.txt                     # Python dependencies
│
└── data/
    └── MY_data/
        └── train/
            ├── Apple/
            ├── cherry/
            ├── mango/
            └── strawberries/
```

---

## 🛠 Tech Stack

| Library          | Purpose                            |
|------------------|------------------------------------|
| `numpy`          | Array operations & data handling   |
| `matplotlib`     | Image visualization                |
| `seaborn`        | Statistical plots                  |
| `scikit-learn`   | SVM model, train/test split, metrics |
| `scikit-image`   | Image resizing (`skimage.transform`) |
| `glob`           | File path loading                  |

---

## 🔬 Methodology

```
Raw Images
    │
    ▼
Load images with plt.imread() + assign labels (0–3)
    │
    ▼
Shuffle dataset (sklearn.utils.shuffle)
    │
    ▼
Resize all images → (500 × 500 × 3) using skimage
    │
    ▼
Flatten to 1D vectors  →  shape: (921, 750000)
    │
    ▼
Train/Test Split (80/20)
    │
    ▼
Train SVC (RBF kernel, default params)
    │
    ▼
Predict on test set → Evaluate with Accuracy Score
```

### Key Steps Explained

1. **Data Loading** — Images are loaded class by class using `glob` and `plt.imread()`, with integer labels assigned (Apple=0, Cherry=1, Mango=2, Strawberries=3).
2. **Visualization** — 12-image grid plots before and after shuffling for sanity check.
3. **Preprocessing** — All images are resized to a fixed `500×500×3` shape using `skimage.transform.resize` to ensure uniform input dimensions.
4. **Feature Extraction** — Each 3D image tensor is flattened into a 1D vector of `750,000` pixel values (500 × 500 × 3).
5. **Model** — `sklearn.svm.SVC()` with default RBF kernel trained on the flattened pixel features.
6. **Evaluation** — Accuracy score on the held-out 20% test set.

---

## 📊 Results

| Metric            | Value     |
|-------------------|-----------|
| **Accuracy**      | **67.03%** |
| Training Time     | ~15 min 36 sec |
| Prediction Time   | ~8 min 59 sec  |
| Test Set Size     | ~184 images |

> ⚠️ Training on raw 500×500 flattened pixels (750K features per sample) is computationally expensive. SVM scales poorly with high-dimensional dense features — see [Future Work](#-limitations--future-work) for improvement ideas.

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/mohammedfavas/fruit-image-classification.git
cd fruit-image-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up the dataset
Download the fruit dataset and place images in:
```
data/MY_data/train/Apple/
data/MY_data/train/cherry/
data/MY_data/train/mango/
data/MY_data/train/strawberries/
```

### 4. Update the path in the notebook
In Cell [1]–[4], update the `glob` paths to point to your local data directory:
```python
Apple = glob.glob(r"data/MY_data/train/Apple/*.*")
```

### 5. Launch Jupyter and run
```bash
jupyter notebook Image_Classification_Project.ipynb
```

---

## ⚙️ Requirements

```
numpy
matplotlib
seaborn
scikit-learn
scikit-image
jupyter
```
Install all with:
```bash
pip install numpy matplotlib seaborn scikit-learn scikit-image jupyter
```

---

## ⚠️ Limitations & Future Work

| Limitation | Suggested Improvement |
|---|---|
| Raw pixel flattening loses spatial structure | Use **CNN (Conv2D)** with TensorFlow/Keras for feature learning |
| SVM is slow on 750K-dim vectors | Reduce dimensions with **PCA** before SVM, or switch to CNN |
| 67% accuracy leaves room for improvement | Apply **Transfer Learning** (ResNet50, MobileNetV2) for 90%+ accuracy |
| No data augmentation | Add flips, rotations, brightness shifts to boost generalization |
| Hardcoded local paths | Use relative paths or `argparse` for portability |
| No confusion matrix / classification report | Add `confusion_matrix` and `classification_report` for class-wise analysis |

---

## 👤 Author

**Mohammed Favas P**
- 📧 [mohammedfavasp94@gmail.com](mailto:mohammedfavasp94@gmail.com)
- 🐙 [github.com/mohammedfavas](https://github.com/mohammedfavas)
- 💼 [linkedin.com/in/mohammedfavas](https://linkedin.com/in/mohammedfavas)

---

## 📄 License

This project is licensed under the **MIT License** — free to use, modify, and distribute with attribution.

---

*If you found this project helpful, consider giving it a ⭐ on GitHub!*
