
# 🎨 ArtVision

### AI-Powered Art Style Recognition & Visual Recommendation System

ArtVision is a Deep Learning application that predicts the artistic style of a painting and recommends visually similar artworks.

## Features

- Art style classification into six categories.
- Visual recommendation of the Top 5 similar paintings.
- MobileNetV2 Transfer Learning and Fine-Tuning.
- Image embeddings and Cosine Similarity.
- Interactive Streamlit application.

## Supported Art Styles

- Baroque
- Cubism
- Expressionism
- Impressionism
- Realism
- Romanticism

## Dataset

- Source: WikiArt resized dataset.
- Total images: 1,800.
- Number of classes: 6.
- Images per class: 300.

| Set | Images |
|---|---:|
| Training | 1,260 |
| Validation | 270 |
| Testing | 270 |
| Total | 1,800 |

## Model Architecture

- MobileNetV2 pretrained on ImageNet.
- Global Average Pooling.
- Dense layer (256 units).
- Dropout (0.3).
- Softmax output (6 classes).

## Results

### Classification
- Test Accuracy: **71.11%**
- Macro F1-score: **0.70**

### Recommendation
- Precision@5: **59.19%**

## Technologies

Python, TensorFlow, Keras, MobileNetV2, NumPy, Pandas, Scikit-learn, Streamlit and Matplotlib.

## Project Structure

```text
ArtVision/
├── app.py
├── requirements.txt
├── README.md
└── notebooks/
    ├── 01_Data_Exploration_Preparation.ipynb
    ├── 02_Art_Style_Classification.ipynb
    ├── 03_Visual_Recommendation_System.ipynb
    └── 04_ArtVision_Streamlit_App.ipynb
