
import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import requests

from io import BytesIO
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ArtVision | Discover Art",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(
    ARTIFACTS_DIR, "best_artvision_model.keras"
)

EMBEDDINGS_PATH = os.path.join(
    ARTIFACTS_DIR, "final_artvision_embeddings.npy"
)

CATALOGUE_PATH = os.path.join(
    ARTIFACTS_DIR, "final_artvision_catalogue.csv"
)

HF_DATASET = "davanstrien/wikiart-resized"
HF_CONFIG = "default"
HF_SPLIT = "train"

class_names = [
    "Baroque",
    "Cubism",
    "Expressionism",
    "Impressionism",
    "Realism",
    "Romanticism"
]


# =====================================================
# PREMIUM VISUAL IDENTITY
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,400;0,500;0,600;0,700;1,400;1,500&display=swap');

:root {
    --bg: #11110F;
    --panel: #1B1A17;
    --panel2: #22211D;
    --gold: #C6A66B;
    --gold-light: #E1C795;
    --cream: #F0E9DC;
    --muted: #A7A092;
    --line: rgba(220, 202, 166, 0.16);
}

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, rgba(198,166,107,.09), transparent 35%),
        var(--bg);
    color: var(--cream);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1320px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p {
    font-family: 'DM Sans', sans-serif;
}

/* NAVIGATION */

.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 13px 0 22px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 65px;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 26px;
    letter-spacing: 2px;
    color: var(--cream);
}

.brand span {
    color: var(--gold);
}

.nav-right {
    font-size: 10px;
    letter-spacing: 2.5px;
    color: var(--muted);
}

/* HERO */

.hero-kicker {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 4px;
    font-weight: 700;
    margin-bottom: 22px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(48px, 6.4vw, 82px);
    line-height: 1.04;
    letter-spacing: -2px;
    color: var(--cream);
    margin: 0;
}

.hero-title em {
    color: var(--gold);
    font-weight: 400;
}

.hero-copy {
    max-width: 570px;
    color: var(--muted);
    font-size: 14px;
    line-height: 2;
    margin-top: 24px;
}

.hero-bottom {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 28px;
}

.hero-pill {
    border: 1px solid rgba(198,166,107,.4);
    border-radius: 30px;
    padding: 8px 14px;
    color: var(--gold-light);
    font-size: 10px;
    letter-spacing: 1.2px;
}

.hero-art {
    background: linear-gradient(145deg, #29251D, #171612);
    border: 1px solid var(--line);
    border-radius: 4px;
    min-height: 310px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    overflow: hidden;
    padding: 30px;
}

.hero-art:before {
    content: "A";
    font-family: 'Playfair Display', serif;
    font-size: 230px;
    font-style: italic;
    color: rgba(198,166,107,.10);
    position: absolute;
    right: 18px;
    bottom: -75px;
}

.hero-art-inner {
    position: relative;
    z-index: 1;
    text-align: center;
}

.hero-art-label {
    font-size: 10px;
    letter-spacing: 3px;
    color: var(--gold);
}

.hero-art-title {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    line-height: 1.3;
    margin-top: 18px;
    color: var(--cream);
}

.hero-art-caption {
    font-size: 11px;
    color: var(--muted);
    margin-top: 15px;
}

/* DIVIDERS AND SECTIONS */

.gold-line {
    width: 55px;
    height: 2px;
    background: var(--gold);
    margin: 55px 0 18px;
}

.section-kicker {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 3px;
    font-weight: 700;
    margin-bottom: 9px;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 35px;
    color: var(--cream);
    line-height: 1.2;
    margin-bottom: 8px;
}

.section-copy {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.8;
    margin-bottom: 24px;
}

/* UPLOAD AREA */

[data-testid="stFileUploader"] {
    background: var(--panel);
    border: 1px dashed rgba(198,166,107,.55);
    border-radius: 5px;
    padding: 18px;
    transition: .25s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--gold-light);
    background: var(--panel2);
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: var(--cream) !important;
}

[data-testid="stImage"] img {
    border-radius: 4px;
}

/* INFO PANELS */

.info-panel {
    background: linear-gradient(145deg, #211F1A, #191815);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 23px;
    margin-bottom: 13px;
    min-height: 125px;
}

.info-number {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.info-title {
    font-family: 'Playfair Display', serif;
    color: var(--cream);
    font-size: 23px;
}

.info-description {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.7;
    margin-top: 7px;
}

/* BUTTONS */

.stButton > button {
    width: 100%;
    min-height: 48px;
    background: var(--gold);
    color: #171510;
    border: 1px solid var(--gold);
    border-radius: 3px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    transition: all .25s ease;
}

.stButton > button:hover {
    background: var(--gold-light);
    border-color: var(--gold-light);
    color: #11110F;
    transform: translateY(-2px);
}

.stButton > button:disabled {
    background: #514A3C;
    color: #B5AA96;
    border-color: #514A3C;
}

/* RESULTS */

.result-panel {
    background: linear-gradient(145deg, #242119, #1A1915);
    border: 1px solid var(--line);
    padding: 27px;
    min-height: 145px;
    border-radius: 5px;
}

.result-label {
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 2.5px;
    margin-bottom: 17px;
}

.result-value {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    color: var(--gold-light);
}

.result-caption {
    color: var(--muted);
    font-size: 11px;
    margin-top: 9px;
}

/* GALLERY */

.gallery-heading {
    font-family: 'Playfair Display', serif;
    font-size: 22px;
    color: var(--cream);
    margin-top: 12px;
}

.gallery-meta {
    color: var(--gold);
    font-size: 10px;
    letter-spacing: 1px;
    margin-top: 7px;
}

.gallery-number {
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 2px;
    margin-top: 12px;
}

div[data-testid="stProgress"] > div > div {
    background-color: var(--gold);
}

div[data-testid="stProgress"] {
    background: #39352B;
}

/* FOOTER */

.footer {
    border-top: 1px solid var(--line);
    margin-top: 75px;
    padding-top: 25px;
    text-align: center;
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 2px;
    line-height: 2.2;
}

.footer strong {
    font-family: 'Playfair Display', serif;
    font-size: 17px;
    color: var(--gold);
    letter-spacing: 3px;
    font-weight: 400;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="navbar">
    <div class="brand">ART<span>VISION</span></div>
    <div class="nav-right">THE ART OF INTELLIGENCE &nbsp; · &nbsp; EST. 2026</div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# HERO SECTION
# =====================================================

hero_left, hero_right = st.columns([1.35, 0.85], gap="large")

with hero_left:
    st.markdown("""
    <div class="hero-kicker">A NEW PERSPECTIVE ON ART</div>
    <div class="hero-title">
        Discover the<br>
        art behind<br>
        <em>every image.</em>
    </div>
    <div class="hero-copy">
        Where art history meets artificial intelligence.
        Explore artistic styles, uncover visual connections,
        and discover paintings through the power of deep learning.
    </div>
    <div class="hero-bottom">
        <span class="hero-pill">✦ DEEP LEARNING</span>
        <span class="hero-pill">ART RECOGNITION</span>
        <span class="hero-pill">VISUAL DISCOVERY</span>
    </div>
    """, unsafe_allow_html=True)

with hero_right:
    st.markdown("""
    <div class="hero-art">
        <div class="hero-art-inner">
            <div class="hero-art-label">ART · TECHNOLOGY · DISCOVERY</div>
            <div class="hero-art-title">
                Every painting<br>has a story.
            </div>
            <div class="hero-art-caption">
                Let artificial intelligence help you explore it.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# LOAD RESOURCES
# =====================================================

@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(MODEL_PATH)

    feature_extractor = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer(
            "global_average_pooling2d"
        ).output
    )

    feature_extractor.trainable = False

    embeddings = np.load(EMBEDDINGS_PATH)

    catalogue = pd.read_csv(CATALOGUE_PATH)

    if len(catalogue) != len(embeddings):
        raise ValueError(
            "Catalogue and embeddings have different lengths."
        )

    if "hf_index" not in catalogue.columns:
        raise ValueError("Missing hf_index column.")

    if catalogue["hf_index"].isna().any():
        raise ValueError("Some hf_index values are missing.")

    return model, feature_extractor, embeddings, catalogue


required_files = [
    MODEL_PATH,
    EMBEDDINGS_PATH,
    CATALOGUE_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Some project files are missing from the artifacts folder.")

    for path in missing_files:
        st.write(path)

    st.stop()

try:
    model, feature_extractor, embeddings, catalogue = load_resources()

except Exception as e:
    st.error(f"Unable to load project resources: {e}")
    st.stop()


# =====================================================
# HUGGING FACE IMAGE RETRIEVAL
# =====================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_artwork_image(hf_index):

    url = "https://datasets-server.huggingface.co/rows"

    params = {
        "dataset": HF_DATASET,
        "config": HF_CONFIG,
        "split": HF_SPLIT,
        "offset": int(hf_index),
        "length": 1
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        rows = response.json().get("rows", [])

        if not rows:
            return None

        image_data = rows[0]["row"].get("image")

        if not image_data or not image_data.get("src"):
            return None

        image_response = requests.get(
            image_data["src"],
            timeout=30
        )

        image_response.raise_for_status()

        return Image.open(
            BytesIO(image_response.content)
        ).convert("RGB")

    except Exception as e:
        print(
            f"Image loading error for HF index {hf_index}: {e}"
        )
        return None


# =====================================================
# AI FUNCTIONS
# =====================================================

def predict_art_style(img):

    img = img.convert("RGB").resize((224, 224))

    img_array = np.expand_dims(
        np.array(img), axis=0
    )

    predictions = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(predictions[0])

    return (
        class_names[predicted_index],
        float(predictions[0][predicted_index]) * 100
    )


def recommend_paintings(img, top_n=5):

    img = img.convert("RGB").resize((224, 224))

    img_array = np.expand_dims(
        np.array(img), axis=0
    )

    query_embedding = feature_extractor.predict(
        img_array,
        verbose=0
    )

    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_n]

    recommendations = catalogue.iloc[top_indices].copy()

    recommendations["similarity"] = similarities[top_indices]

    return recommendations


# =====================================================
# ARTWORK EXPLORER
# =====================================================

st.markdown("""
<div class="gold-line"></div>
<div class="section-kicker">01 / THE EXPERIENCE</div>
<div class="section-heading">Explore an artwork</div>
<div class="section-copy">
Bring a painting into the gallery. Our AI will analyze its style
and find artworks with similar visual characteristics.
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1], gap="large")

with left:

    uploaded_file = st.file_uploader(
        "SELECT YOUR ARTWORK",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG."
    )

    if uploaded_file is not None:

        try:
            img = Image.open(uploaded_file).convert("RGB")

            st.image(
                img,
                caption="YOUR SELECTED ARTWORK",
                use_container_width=True
            )

        except Exception:
            st.error(
                "Unable to read this image. Please upload another file."
            )
            st.stop()

    else:
        st.markdown("""
        <div class="hero-art" style="min-height:310px;">
            <div class="hero-art-inner">
                <div style="font-size:43px;color:#C6A66B;">✧</div>
                <div class="hero-art-title">
                    Your next discovery<br>starts here.
                </div>
                <div class="hero-art-caption">
                    Upload a painting to enter the gallery.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

with right:

    st.markdown("""
    <div class="info-panel">
        <div class="info-number">01 — RECOGNITION</div>
        <div class="info-title">Art Style Analysis</div>
        <div class="info-description">
            Discover the artistic identity of a painting
            through a MobileNetV2 deep learning model.
        </div>
    </div>

    <div class="info-panel">
        <div class="info-number">02 — DISCOVERY</div>
        <div class="info-title">Visual Recommendations</div>
        <div class="info-description">
            Explore visually related artworks using deep
            image embeddings and cosine similarity.
        </div>
    </div>
    """, unsafe_allow_html=True)

    analyze = st.button(
        "✦  DISCOVER THIS ARTWORK",
        disabled=uploaded_file is None
    )


# =====================================================
# ANALYSIS AND RESULTS
# =====================================================

if uploaded_file is not None and analyze:

    with st.spinner(
        "Exploring the artistic identity of your painting..."
    ):

        predicted_style, confidence = predict_art_style(img)

        recommendations = recommend_paintings(
            img,
            top_n=5
        )

    st.session_state["artvision_style"] = predicted_style
    st.session_state["artvision_confidence"] = confidence
    st.session_state["artvision_recommendations"] = recommendations

# Clear previous results when a new image is uploaded
if uploaded_file is not None and "artvision_recommendations" in st.session_state:

    predicted_style = st.session_state["artvision_style"]
    confidence = st.session_state["artvision_confidence"]
    recommendations = st.session_state["artvision_recommendations"]

    st.markdown("""
    <div class="gold-line"></div>
    <div class="section-kicker">02 / THE DISCOVERY</div>
    <div class="section-heading">Your artwork, revealed.</div>
    <div class="section-copy">
    An artistic interpretation generated by our AI system.
    </div>
    """, unsafe_allow_html=True)

    result1, result2 = st.columns(2, gap="medium")

    with result1:
        st.markdown(f"""
        <div class="result-panel">
            <div class="result-label">PREDICTED ARTISTIC STYLE</div>
            <div class="result-value">{predicted_style}</div>
            <div class="result-caption">Identified by the classification model</div>
        </div>
        """, unsafe_allow_html=True)

    with result2:
        st.markdown(f"""
        <div class="result-panel">
            <div class="result-label">MODEL CONFIDENCE</div>
            <div class="result-value">{confidence:.2f}%</div>
            <div class="result-caption">Probability assigned to the predicted class</div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(min(confidence / 100, 1.0))

    st.markdown("""
    <div class="gold-line"></div>
    <div class="section-kicker">03 / THE COLLECTION</div>
    <div class="section-heading">Curated visual discoveries</div>
    <div class="section-copy">
    Five artworks selected from our collection based on visual similarity.
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(5, gap="medium")

    for i, (col, (_, row)) in enumerate(
        zip(cols, recommendations.iterrows())
    ):

        with col:

            artwork_image = get_artwork_image(
                int(row["hf_index"])
            )

            if artwork_image is not None:

                st.image(
                    artwork_image,
                    use_container_width=True
                )

            else:
                st.markdown("""
                <div class="info-panel">
                    <div class="info-description">
                        Artwork image unavailable
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="gallery-number">ARTWORK 0{i + 1}</div>
            <div class="gallery-heading">{row['style']}</div>
            <div class="gallery-meta">
                VISUAL SIMILARITY · {row['similarity']:.2f}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-copy" style="margin-top:25px;">
        Note: Similarity scores represent cosine similarity between
        visual feature embeddings. They are not classification probabilities.
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <strong>ARTVISION</strong>
    <br>
    AI ART RECOGNITION & VISUAL RECOMMENDATION
    <br>
    DISCOVER THE ART BEHIND EVERY IMAGE · 2026
</div>
""", unsafe_allow_html=True)
