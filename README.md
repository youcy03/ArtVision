# 🎨 ArtVision

### AI-Powered Art Style Recognition & Visual Recommendation System

ArtVision is a Deep Learning project that combines **Computer Vision** and **Visual Recommendation** to analyze paintings, recognize their artistic styles, and recommend visually similar artworks.

## ✨ Features

- **Art Style Classification:** Predicts the artistic style of an uploaded painting.
- **Visual Recommendations:** Recommends the Top 5 visually similar paintings.
- **Transfer Learning:** Uses a pretrained MobileNetV2 model with fine-tuning.
- **Image Embeddings:** Extracts visual features from paintings.
- **Similarity Search:** Uses Cosine Similarity to retrieve similar artworks.
- **Interactive Interface:** Provides an easy-to-use Streamlit application.

## 🎨 Supported Art Styles

The model recognizes six artistic styles:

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

*Note: The dataset images are not included in this repository. Refer to the original dataset source and its usage terms.*

## 🧠 Model Architecture

ArtVision uses **MobileNetV2**, pretrained on ImageNet, as its feature extraction backbone.

The classification architecture consists of:

1. MobileNetV2 (pretrained on ImageNet)
2. Global Average Pooling
3. Dense Layer (256 units, ReLU)
4. Dropout (0.3)
5. Softmax Output Layer (6 classes)

The model is trained using Transfer Learning followed by Fine-Tuning.

## 📈 Results

### 1. Art Style Classification

| Metric | Score |
|---|---:|
| Test Accuracy | **71.11%** |
| Macro F1-Score | **0.70** |

### 2. Visual Recommendation

The recommendation system extracts image embeddings and compares them using Cosine Similarity.

| Metric | Score |
|---|---:|
| Precision@5 | **59.19%** |

Precision@5 measures the proportion of relevant paintings among the five recommended results.

## 🛠️ Technologies

- **Programming:** Python
- **Deep Learning:** TensorFlow, Keras
- **Computer Vision:** MobileNetV2, Pillow
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib
- **Web Application:** Streamlit

## 📁 Project Structure

```text
ArtVision/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── artifacts/
│   ├── best_artvision_model.keras
│   ├── artvision_embeddings.npy
│   └── artvision_catalogue.csv
│
└── notebooks/
    ├── 01_Data_Exploration_Preparation.ipynb
    ├── 02_Art_Style_Classification.ipynb
    ├── 03_Visual_Recommendation_System.ipynb
    └── 04_ArtVision_Streamlit_App.ipynb
```

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/youcy03/ArtVision.git
cd ArtVision
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

*Note: Running the application requires the dataset images to be available locally and the dataset paths to be configured correctly.*

## 🔮 Future Improvements

- Improve classification performance, especially for challenging art styles.
- Enhance the visual recommendation system.
- Deploy the application for public access.
- Improve the user interface and overall user experience.

## 👩‍💻 Project

**ArtVision – AI Art Recognition & Visual Recommendation System**

Developed as a Deep Learning project combining Computer Vision and Recommendation Systems.

**GitHub Repository:** [youcy03/ArtVision](https://github.com/youcy03/ArtVision)

**Live Demo:** Coming Soon 🚀
