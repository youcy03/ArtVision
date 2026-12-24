# 🎨 ArtVision

### AI-Powered Art Style Recognition & Visual Recommendation System

ArtVision is a Deep Learning project that combines **Computer Vision** and **Visual Recommendation** to analyze paintings, recognize their artistic styles, and recommend visually similar artworks.

<p align="center">

• [🚀 Live Demo](https://artvision.streamlit.app/) 
• [📂 GitHub Repository](https://github.com/youcy03/ArtVision)

</p>

## ✨ Features

- **Art Style Classification:** Predicts the artistic style of an uploaded painting.
- **Visual Recommendations:** Recommends the Top 5 visually similar paintings.
- **Transfer Learning:** Uses a pretrained MobileNetV2 model with fine-tuning.
- **Image Embeddings:** Extracts visual features from paintings.
- **Similarity Search:** Uses Cosine Similarity to retrieve similar artworks.
- **Interactive Interface:** Provides an easy-to-use Streamlit application.

## 🎨 Supported Art Styles

- Baroque
- Cubism
- Expressionism
- Impressionism
- Realism
- Romanticism

## 📊 Dataset

The project uses the **WikiArt Resized Dataset**.

| Description | Value |
|---|---:|
| Total images | 1,800 |
| Number of classes | 6 |
| Images per class | 300 |

### Dataset Split

| Set | Images | Percentage |
|---|---:|---:|
| Training | 1,260 | 70% |
| Validation | 270 | 15% |
| Testing | 270 | 15% |
| **Total** | **1,800** | **100%** |

The dataset is split using stratified sampling to preserve class distribution.

*Note: Dataset images are not included in this repository. Refer to the original dataset source and its usage terms.*

## 🧠 Model Architecture

- MobileNetV2 pretrained on ImageNet.
- Global Average Pooling.
- Dense Layer (256 units, ReLU).
- Dropout (0.3).
- Softmax Output Layer (6 classes).

The model is trained using Transfer Learning followed by Fine-Tuning.

## 📈 Results

### Art Style Classification

| Metric | Score |
|---|---:|
| Test Accuracy | **71.11%** |
| Macro F1-Score | **0.70** |

### Visual Recommendation

The recommendation system extracts image embeddings and compares them using Cosine Similarity.

| Metric | Score |
|---|---:|
| Precision@5 | **59.19%** |

## 🛠️ Technologies

Python, TensorFlow, Keras, MobileNetV2, NumPy, Pandas, Scikit-learn, Streamlit, Matplotlib and Pillow.

## 📁 Project Structure

```text
ArtVision/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── artifacts/
│   ├── best_artvision_model.keras
│   ├── artvision_embeddings.npy
│   └── artvision_catalogue.csv
└── notebooks/
    ├── 01_Data_Exploration_Preparation.ipynb
    ├── 02_Art_Style_Classification.ipynb
    ├── 03_Visual_Recommendation_System.ipynb
    └── 04_ArtVision_Streamlit_App.ipynb
