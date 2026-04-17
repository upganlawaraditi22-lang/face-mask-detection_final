# 😷 Face Mask Detection — Real-Time with Streamlit

A real-time Face Mask Detection web app built with **Python**, **TensorFlow/Keras**, **OpenCV**, and **Streamlit**.  
Detects whether a person is wearing a face mask or not — live via webcam or uploaded image.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🚀 Live Demo

👉 [Click here to try the app](#) ← *(replace with your Streamlit Cloud URL after deploying)*

---

## 📸 Screenshots

> Add screenshots of your running app here after deployment.

---

## 🗂️ Project Structure

```
face_mask_detection/
│
├── dataset/
│   ├── with_mask/          ← training images (with mask)
│   └── without_mask/       ← training images (without mask)
│
├── app.py                  ← Streamlit web app (main entry point)
├── train_model.py          ← Model training script
├── detect_mask.py          ← Local webcam detection script
├── mask_detector.h5        ← Trained model (generated after training)
├── requirements.txt        ← Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/face-mask-detection.git
cd face-mask-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Get the dataset from Kaggle:  
👉 https://www.kaggle.com/datasets/omkargurav/face-mask-dataset

Place images in:
```
dataset/with_mask/
dataset/without_mask/
```

### 4. Train the model
```bash
python train_model.py
```
This generates `mask_detector.h5`.

### 5. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 🧠 How It Works

| Component | Role |
|---|---|
| **MobileNetV2** | Pre-trained CNN for feature extraction |
| **Custom Head** | Classifies mask vs. no mask |
| **Haar Cascade** | Fast face detection (OpenCV built-in) |
| **Streamlit** | Web interface for image upload & webcam |

---

## 📦 Tech Stack

- Python 3.8+
- TensorFlow / Keras
- OpenCV
- Streamlit
- scikit-learn
- NumPy

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use and modify it.

---

## 🙌 Acknowledgements

- Dataset: [Kaggle - Face Mask Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)
- Base model: [MobileNetV2](https://arxiv.org/abs/1801.04381)
