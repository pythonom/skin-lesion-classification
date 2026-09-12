"""
SkinScan AI – AI-Assisted Skin Lesion Classification
Healthcare + Dermatology + AI Platform
Uses MobileNetV2 Deep Feature Extraction trained on the HAM10000 dataset
for 7-class Skin Cancer & Lesion Classification with Grad-CAM Explainability.

"Healthy Skin. Happier You."
Developed by Om Mathur
"""

import os
import textwrap
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
import tensorflow as tf
import matplotlib
import matplotlib.cm

# ─── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="SkinScan AI – AI-Assisted Skin Lesion Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Class Metadata & Ontology (PRESERVED EXACTLY) ────────────────
CLASS_LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_INFO = {
    "akiec": {
        "full_name": "Actinic Keratoses / Intraepithelial Carcinoma",
        "risk": "Pre-cancerous",
        "color": "#D97706",
        "emoji": "⚠️",
        "category": "Keratinocyte Lesion",
        "description": "Rough, scaly patches on sun-damaged skin. Considered precancerous as they can evolve into invasive Squamous Cell Carcinoma (SCC) if left untreated.",
        "action": "Schedule a dermatologist consultation within 2-4 weeks for evaluation and potential cryotherapy or topical field treatment.",
    },
    "bcc": {
        "full_name": "Basal Cell Carcinoma",
        "risk": "Malignant",
        "color": "#DC2626",
        "emoji": "🔴",
        "category": "Non-Melanoma Skin Cancer",
        "description": "The most prevalent form of skin cancer. Arises from basal cells in the lower epidermis. Slow-growing, locally invasive, but rarely metastasizes.",
        "action": "Urgent dermatological assessment required for biopsy and surgical excision or Mohs micrographic surgery.",
    },
    "bkl": {
        "full_name": "Benign Keratosis-like Lesions",
        "risk": "Benign",
        "color": "#059669",
        "emoji": "🟢",
        "category": "Benign Epithelial Tumor",
        "description": "Includes seborrheic keratoses, solar lentigines, and lichen planus-like keratoses. Non-cancerous, waxy, or pigmented growths common with aging.",
        "action": "Generally harmless. Clinical monitoring recommended if lesion changes color, bleeds, or causes discomfort.",
    },
    "df": {
        "full_name": "Dermatofibroma",
        "risk": "Benign",
        "color": "#10B981",
        "emoji": "🟢",
        "category": "Benign Fibrous Histiocytoma",
        "description": "Common benign dermal nodule, often occurring on lower limbs. Characterized by the 'dimple sign' upon lateral compression.",
        "action": "No medical intervention needed unless symptomatic or cosmetically undesirable.",
    },
    "mel": {
        "full_name": "Melanoma",
        "risk": "Malignant (High Risk)",
        "color": "#991B1B",
        "emoji": "🚨",
        "category": "Melanocytic Malignancy",
        "description": "The most aggressive form of skin cancer arising from melanocytes. Can rapidly metastasize via lymphatic and vascular channels if not caught early.",
        "action": "CRITICAL: Immediate emergency dermatologist consultation and excisional biopsy strongly advised.",
    },
    "nv": {
        "full_name": "Melanocytic Nevi (Mole)",
        "risk": "Benign",
        "color": "#059669",
        "emoji": "🟢",
        "category": "Benign Melanocytic Proliferation",
        "description": "Common benign moles formed by organized clusters of melanocytes. Symmetric, uniform borders, and even coloration.",
        "action": "Normal skin variation. Track with routine skin self-exams using the ABCDE melanoma protocol.",
    },
    "vasc": {
        "full_name": "Vascular Lesions",
        "risk": "Benign",
        "color": "#0284C7",
        "emoji": "🔵",
        "category": "Vascular Malformation",
        "description": "Includes cherry angiomas, angiokeratomas, and pyogenic granulomas. Composed of blood vessels near the skin surface.",
        "action": "Benign vascular growth. Consult a physician if frequent bleeding or rapid size increase occurs.",
    },
}

SAMPLE_IMAGES = {
    "Reddish Scaly Lesion (Sample A)": "samples/sample_melanoma.jpg",
    "Pigmented Mole (Sample B)": "samples/sample_mole.jpg",
    "Light Keratosis (Sample C)": "samples/sample_keratosis.jpg",
}

# ─── UI Healthcare Color Palette ──────────────────────────────────
HEALTHCARE_COLORS = {
    "akiec": "#D97706",
    "bcc": "#DC2626",
    "bkl": "#059669",
    "df": "#10B981",
    "mel": "#991B1B",
    "nv": "#059669",
    "vasc": "#0284C7",
}

# ─── Custom CSS (Polished Clinical Healthcare + Dermatology + AI) ─
st.markdown(textwrap.dedent("""\
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #0F172A;
    }

    /* Soft clinical background */
    .stApp {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #0F172A !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    p, span, label {
        color: #334155;
    }

    /* =======================================================
       SIDEBAR — Deep Medical Navy with crisp, high-contrast text
       ======================================================= */
    [data-testid="stSidebar"] {
        background-color: #0F1E36 !important;
        border-right: 1px solid #1E2E48 !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] li {
        color: #E2E8F0 !important;
        font-size: 0.9rem;
    }

    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {
        color: #94A3B8 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #1E2E48 !important;
        margin: 1.2rem 0 !important;
    }

    /* Sidebar Checkbox */
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label {
        color: #F8FAFC !important;
        font-weight: 500 !important;
        cursor: pointer;
    }

    /* Sidebar Selectbox */
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #182844 !important;
        border: 1px solid #2B4265 !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #FFFFFF !important;
    }

    /* Sidebar Slider */
    [data-testid="stSidebar"] [data-testid="stSlider"] label {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] [data-testid="stThumbValue"] {
        color: #38BDF8 !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stTickBarMax"] {
        color: #94A3B8 !important;
    }

    /* Sidebar Code Tags (System Specs) */
    [data-testid="stSidebar"] code {
        background-color: rgba(56, 189, 248, 0.12) !important;
        color: #38BDF8 !important;
        border: 1px solid rgba(56, 189, 248, 0.25) !important;
        border-radius: 4px !important;
        padding: 2px 6px !important;
        font-size: 0.82rem !important;
    }

    /* Sidebar Tip Card */
    .sidebar-tip-card {
        background: rgba(14, 165, 233, 0.09);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem;
        margin-top: 0.5rem;
    }
    .sidebar-tip-card p {
        color: #CBD5E1 !important;
        font-size: 0.82rem !important;
        line-height: 1.45;
        margin: 0;
    }

    /* =======================================================
       MAIN TABS — Clean Medical Pills
       ======================================================= */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 18px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #475569 !important;
        border: none !important;
        background: transparent;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0369A1 !important;
        background-color: #F0F9FF;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F4C81 !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        box-shadow: 0 2px 8px rgba(15, 76, 129, 0.25);
    }
    .stTabs [aria-selected="true"] * {
        color: #FFFFFF !important;
    }

    /* Transparent header bar */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* White Cards / Border Wrappers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03), 0 1px 2px rgba(15, 23, 42, 0.02) !important;
        padding: 0.6rem;
    }

    /* File Uploader styling */
    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border-radius: 12px;
    }
    [data-testid="stFileDropzone"] {
        background-color: #FAFAFA !important;
        border: 2px dashed #CBD5E1 !important;
        border-radius: 12px !important;
        padding: 1.6rem !important;
        transition: all 0.2s ease;
    }
    [data-testid="stFileDropzone"]:hover {
        border-color: #0F4C81 !important;
        background-color: #F0F9FF !important;
    }
    [data-testid="stFileDropzone"] * {
        color: #334155 !important;
    }

    /* Metrics styling */
    [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-weight: 800 !important;
        font-size: 1.85rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }

    /* Main Brand Header Component */
    .app-header {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 1.8rem 1.6rem 1.4rem 1.6rem;
        text-align: center;
        margin-bottom: 1.1rem;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0F4C81;
        box-shadow: 0 4px 6px -1px rgba(15, 23, 42, 0.04), 0 2px 4px -1px rgba(15, 23, 42, 0.02);
    }
    .header-title-row {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.6rem;
        margin-bottom: 0.2rem;
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.03em;
        margin: 0;
    }
    .header-tagline {
        font-size: 0.88rem;
        font-weight: 600;
        color: #0D9488;
        letter-spacing: 0.02em;
        margin-bottom: 0.35rem;
    }
    .header-subtitle {
        color: #475569;
        font-size: 0.96rem;
        font-weight: 500;
        margin-bottom: 0.9rem;
    }
    .header-badge {
        display: inline-block;
        background-color: #F0F9FF;
        color: #0369A1;
        border-radius: 16px;
        padding: 0.3rem 0.85rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.18rem;
        border: 1px solid #BAE6FD;
    }
    .header-credit {
        margin-top: 0.75rem;
        font-size: 0.82rem;
        color: #64748B;
    }
    .header-credit b {
        color: #0F4C81;
    }

    /* Medical disclaimer banner */
    .disclaimer-banner {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #F59E0B;
        border-radius: 10px;
        padding: 0.75rem 1.15rem;
        font-size: 0.84rem;
        color: #92400E;
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }

    /* Grad-CAM caption card */
    .gradcam-caption {
        background-color: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0284C7;
        border-radius: 10px;
        padding: 0.85rem 1.2rem;
        font-size: 0.85rem;
        color: #0369A1;
        line-height: 1.55;
        margin-top: 0.8rem;
    }

    /* Pipeline step cards */
    .pipeline-step {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 0.75rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .pipeline-step .step-icon {
        font-size: 1.8rem;
        margin-bottom: 0.35rem;
    }
    .pipeline-step .step-title {
        font-weight: 700;
        color: #0F172A;
        font-size: 0.88rem;
        margin-bottom: 0.2rem;
    }
    .pipeline-step .step-detail {
        font-size: 0.76rem;
        color: #64748B;
    }
    .pipeline-arrow {
        text-align: center;
        color: #94A3B8;
        font-size: 1.5rem;
        padding-top: 1.1rem;
        font-weight: 700;
    }

    /* Healthcare / Prevention Cards */
    .prevention-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .prevention-card:hover {
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06);
    }
    .prevention-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .prevention-text {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.55;
        margin: 0;
    }

    /* Subtle footer */
    .app-footer {
        text-align: center;
        padding: 1.2rem 1rem;
        color: #64748B;
        font-size: 0.83rem;
        line-height: 1.6;
    }
    .app-footer strong {
        color: #0F172A;
    }
    .footer-motto {
        color: #0D9488;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
    }

    /* Hide default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""), unsafe_allow_html=True)


# ─── Model Loader & Preprocessing (UNCHANGED ML LOGIC) ────────────
@st.cache_resource(show_spinner=False)
def load_keras_model():
    """Load and cache the trained MobileNetV2 model."""
    model_path = os.path.join(os.path.dirname(__file__), "mobilenet_feature_extract.keras")
    return tf.keras.models.load_model(model_path)


def preprocess_image(pil_img: Image.Image):
    """Resize to 224x224 and scale with MobileNetV2 preprocessing."""
    img_resized = pil_img.resize((224, 224))
    if img_resized.mode != "RGB":
        img_resized = img_resized.convert("RGB")
    arr = np.array(img_resized, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ─── Grad-CAM (Inference-Time Visualization Only) ─────────────────
def generate_gradcam(model, img_array, class_idx):
    """
    Generate Grad-CAM heatmap using the existing model's MobileNetV2 features.
    """
    img_tensor = tf.cast(tf.convert_to_tensor(img_array), tf.float32)

    with tf.GradientTape() as tape:
        conv_output = model.layers[1](img_tensor)
        tape.watch(conv_output)

        x = model.layers[2](conv_output)
        x = model.layers[3](x)
        x = model.layers[4](x, training=False)
        predictions = model.layers[5](x)

        class_score = predictions[:, class_idx]

    grads = tape.gradient(class_score, conv_output)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(
        conv_output * weights[:, tf.newaxis, tf.newaxis, :], axis=-1
    )
    cam = tf.squeeze(cam)
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)

    return cam.numpy()


def create_gradcam_visualizations(heatmap_array, original_pil_img):
    """
    Create colorized heatmap and overlay images from a Grad-CAM array.
    """
    img_rgb = original_pil_img.convert("RGB")
    w, h = img_rgb.size

    heatmap_uint8 = np.uint8(heatmap_array * 255)
    heatmap_pil = Image.fromarray(heatmap_uint8).resize((w, h), Image.BILINEAR)
    heatmap_resized = np.array(heatmap_pil) / 255.0

    try:
        cmap = matplotlib.colormaps["jet"]
    except AttributeError:
        cmap = matplotlib.cm.get_cmap("jet")
    colored = cmap(heatmap_resized)
    heatmap_rgb = np.uint8(colored[:, :, :3] * 255)
    heatmap_img = Image.fromarray(heatmap_rgb)

    overlay = Image.blend(img_rgb, heatmap_img, alpha=0.4)

    return heatmap_img, overlay


# ─── SIDEBAR (Deep Medical Navy with High Contrast) ───────────────
with st.sidebar:
    st.markdown(textwrap.dedent("""\
    <div style="padding: 0.4rem 0 0.8rem 0;">
        <div style="font-size: 1.45rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em;">🔬 SkinScan AI</div>
        <div style="font-size: 0.82rem; font-weight: 600; color: #38BDF8; margin-top: 2px;">Healthy Skin. Happier You.</div>
        <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">AI-Assisted Dermatology Platform</div>
    </div>
    """), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🖼️ Image Selection")
    use_sample = st.checkbox("Use Demo Sample Image", value=False)
    sample_choice = None
    if use_sample:
        sample_choice = st.selectbox("Select Sample Lesion:", list(SAMPLE_IMAGES.keys()))

    st.markdown("---")
    st.markdown("#### ⚙️ Diagnostic Settings")
    confidence_threshold = st.slider(
        "Confidence Alert Threshold (%)",
        min_value=10,
        max_value=90,
        value=40,
        help="Flag an alert if the primary prediction confidence falls below this threshold.",
    )

    st.markdown("---")
    st.markdown("#### 📋 System Specifications")
    st.markdown("""\
- **Architecture**: `MobileNetV2`
- **Pre-training**: ImageNet Weights
- **Dataset**: HAM10000 (10,015 images)
- **Input Size**: `224 × 224 × 3`
- **Output**: `7 Lesion Classes`
- **Explainability**: Grad-CAM
""")

    st.markdown("---")
    st.markdown(textwrap.dedent("""\
    <div class="sidebar-tip-card">
        <p>💡 <strong>Clinical Tip:</strong> For optimal classification accuracy, use high-resolution dermoscopic captures with uniform, non-glare lighting.</p>
    </div>
    """), unsafe_allow_html=True)


# ─── MAIN HEADER ──────────────────────────────────────────────────
st.markdown(textwrap.dedent("""\
<div class="app-header">
    <div class="header-title-row">
        <h1 class="header-title">🔬 SkinScan AI</h1>
    </div>
    <div class="header-tagline">"Healthy Skin. Happier You."</div>
    <div class="header-subtitle">AI-Assisted Skin Lesion Classification · Deep Learning Dermoscopic Analysis</div>
    <div style="margin-bottom: 0.4rem;">
        <span class="header-badge">⚡ MobileNetV2 Architecture</span>
        <span class="header-badge">🎯 7 HAM10000 Lesion Classes</span>
        <span class="header-badge">🧠 Grad-CAM Explainability</span>
        <span class="header-badge">🛡️ Automated Risk Profiling</span>
    </div>
    <div class="header-credit">Developed by <b>Om Mathur</b> · AI Healthcare Demonstration</div>
</div>
"""), unsafe_allow_html=True)

# ─── MEDICAL DISCLAIMER BANNER ───────────────────────────────────
st.markdown(textwrap.dedent("""\
<div class="disclaimer-banner">
    ⚠️ <strong>Medical Disclaimer:</strong> SkinScan AI is an AI-assisted classification system
    intended for educational, research, and demonstration purposes. AI predictions should not be
    considered a substitute for professional medical diagnosis. Always consult a qualified dermatologist
    for clinical evaluation.
</div>
"""), unsafe_allow_html=True)

# ─── TABS NAVIGATION ──────────────────────────────────────────────
# Core ML sections (1-4) together + Supporting Healthcare sections (5-6)
tab_scan, tab_explain, tab_kb, tab_model, tab_care, tab_contact = st.tabs([
    "🔬 Diagnostic Scanner",
    "🧠 Explainability & Analysis",
    "📚 Lesion Knowledge Base",
    "⚙️ Model Architecture",
    "💡 Skin Care & Prevention",
    "📩 Contact",
])

active_image = None
active_image_name = None


# ═══════════════════════════════════════════════════════════════════
# TAB 1: DIAGNOSTIC SCANNER
# ═══════════════════════════════════════════════════════════════════
with tab_scan:
    col_up1, col_up2 = st.columns([1.15, 1], gap="medium")

    with col_up1:
        st.markdown("#### 📤 Upload Dermoscopic Image")
        uploaded_file = st.file_uploader(
            "Drag & drop a skin lesion image or click to browse",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supports dermoscopic captures and high-resolution dermatological photos.",
        )

    with col_up2:
        st.markdown("#### 💡 Clinical Workflow")
        st.markdown("""\
1. **Upload** a dermoscopic image or select a **demo sample** in the sidebar.
2. The **MobileNetV2** model extracts deep features and computes softmax probabilities across 7 lesion classes.
3. Review the **prediction**, **confidence**, **risk level**, and **recommended action**.
4. Visit **Explainability & Analysis** for Grad-CAM attention maps and detailed analytics.
""")

    # Resolve image source
    if use_sample and sample_choice:
        sample_path = SAMPLE_IMAGES[sample_choice]
        if os.path.exists(sample_path):
            active_image = Image.open(sample_path)
            active_image_name = sample_choice
    elif uploaded_file is not None:
        active_image = Image.open(uploaded_file)
        active_image_name = uploaded_file.name

    if active_image is not None:
        st.markdown("---")

        with st.spinner("Analyzing image — running MobileNetV2 inference..."):
            model = load_keras_model()
            processed_tensor = preprocess_image(active_image)
            raw_preds = model.predict(processed_tensor, verbose=0)[0]

        top_idx = int(np.argmax(raw_preds))
        top_code = CLASS_LABELS[top_idx]
        top_conf = float(raw_preds[top_idx]) * 100
        top_info = CLASS_INFO[top_code]

        sorted_probs = np.sort(raw_preds)[::-1]
        top1_prob = sorted_probs[0]
        top2_prob = sorted_probs[1]
        margin = (top1_prob - top2_prob) * 100

        c_left, c_right = st.columns([1, 1.25], gap="large")

        with c_left:
            st.markdown("##### 🔍 Image Preview")
            st.image(active_image, caption=f"Source: {active_image_name}", use_container_width=True)

            with st.container(border=True):
                st.write(f"📏 **Original Dimensions:** {active_image.size[0]} × {active_image.size[1]} px")
                st.write(f"🎨 **Color Space:** {active_image.mode}")
                st.write("📐 **Model Input Resolution:** 224 × 224 px (normalized)")

        with c_right:
            st.markdown("##### 🩺 AI Diagnostic Assessment")

            with st.container(border=True):
                col_head1, col_head2 = st.columns([2, 1])

                with col_head1:
                    st.caption(f"PRIMARY PREDICTION ({top_code.upper()})")
                    st.subheader(f"{top_info['emoji']} {top_info['full_name']}")
                    st.caption(f"Category: {top_info['category']}")

                with col_head2:
                    if "Malignant" in top_info["risk"]:
                        st.error(f"🚨 {top_info['risk']}")
                    elif "Pre-cancerous" in top_info["risk"]:
                        st.warning(f"⚠️ {top_info['risk']}")
                    else:
                        st.success(f"🟢 {top_info['risk']}")

                st.markdown("---")

                st.metric(
                    label="Prediction Confidence",
                    value=f"{top_conf:.1f}%",
                    delta=f"+{margin:.1f}% margin vs 2nd class",
                )
                st.progress(min(max(float(top_conf / 100.0), 0.0), 1.0))

                st.write(f"**Clinical Summary:** {top_info['description']}")

                if "Malignant" in top_info["risk"]:
                    st.error(f"🩺 **Recommended Action:** {top_info['action']}")
                elif "Pre-cancerous" in top_info["risk"]:
                    st.warning(f"🩺 **Recommended Action:** {top_info['action']}")
                else:
                    st.info(f"🩺 **Recommended Action:** {top_info['action']}")

            if top_conf < confidence_threshold:
                st.warning(
                    f"⚠️ **Low Confidence Alert:** Top prediction confidence ({top_conf:.1f}%) "
                    f"is below your configured threshold of {confidence_threshold}%. "
                    f"Secondary clinical review is strongly advised."
                )

        # Top 3 predictions summary
        st.markdown("---")
        st.markdown("#### 📋 Top Predictions Summary")
        sorted_indices = np.argsort(raw_preds)[::-1][:3]
        cols_top3 = st.columns(3)
        for i, idx in enumerate(sorted_indices):
            code = CLASS_LABELS[idx]
            info = CLASS_INFO[code]
            conf = float(raw_preds[idx]) * 100
            with cols_top3[i]:
                with st.container(border=True):
                    risk_label = info["risk"]
                    st.caption(f"RANK #{i + 1}")
                    st.markdown(f"**{info['emoji']} {info['full_name']}**")
                    st.metric(label="Confidence", value=f"{conf:.1f}%")
                    if "Malignant" in risk_label:
                        st.error(f"{risk_label}")
                    elif "Pre-cancerous" in risk_label:
                        st.warning(f"{risk_label}")
                    else:
                        st.success(f"{risk_label}")

    else:
        st.info(
            "👆 Upload a dermoscopic image above or enable **'Use Demo Sample Image'** "
            "in the sidebar to begin analysis."
        )


# ═══════════════════════════════════════════════════════════════════
# TAB 2: EXPLAINABILITY & ANALYSIS
# ═══════════════════════════════════════════════════════════════════
with tab_explain:
    if active_image is not None and "raw_preds" in dir():
        st.markdown("### 🧠 Model Explainability (Grad-CAM)")
        st.markdown(
            "Visual transparency into the deep feature attention driving MobileNetV2 predictions via "
            "**Gradient-weighted Class Activation Mapping (Grad-CAM)**."
        )

        gradcam_success = False
        with st.spinner("Generating Grad-CAM visualization..."):
            try:
                model = load_keras_model()
                processed = preprocess_image(active_image)
                heatmap = generate_gradcam(model, processed, top_idx)
                heatmap_img, overlay_img = create_gradcam_visualizations(heatmap, active_image)
                gradcam_success = True
            except Exception as e:
                gradcam_error = str(e)

        if gradcam_success:
            col_gc1, col_gc2, col_gc3 = st.columns(3, gap="medium")
            with col_gc1:
                st.markdown("##### Original Lesion")
                st.image(active_image, use_container_width=True)
            with col_gc2:
                st.markdown("##### Grad-CAM Heatmap")
                st.image(heatmap_img, use_container_width=True)
            with col_gc3:
                st.markdown("##### Attention Overlay")
                st.image(overlay_img, use_container_width=True)

            st.markdown(textwrap.dedent("""\
            <div class="gradcam-caption">
                🔍 <strong>Clinical Interpretation:</strong> Highlighted regions (warm colors: red/yellow) indicate spatial dermoscopic features
                that contributed most strongly to the model's classification decision. Cooler regions (blue) indicate minimal influence.
                Grad-CAM provides transparency into deep feature attention for clinical review; it does not constitute definitive proof of diagnosis.
            </div>
            """), unsafe_allow_html=True)
        else:
            st.warning(f"⚠️ Could not generate Grad-CAM visualization. Error: {gradcam_error}")

        st.markdown("---")

        st.markdown("### 📈 Prediction Analysis & Uncertainty")

        epsilon = 1e-12
        probs_norm = raw_preds / np.sum(raw_preds)
        entropy = -np.sum(probs_norm * np.log2(probs_norm + epsilon))
        max_entropy = np.log2(len(CLASS_LABELS))
        uncertainty_index = (entropy / max_entropy) * 100

        col_met1, col_met2 = st.columns([1.2, 1], gap="large")

        with col_met1:
            with st.container(border=True):
                st.markdown("#### Confidence & Uncertainty Metrics")
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Top Confidence", f"{top_conf:.1f}%")
                with m2:
                    st.metric("Probability Margin", f"+{margin:.1f}%")
                with m3:
                    st.metric("Uncertainty Index", f"{uncertainty_index:.1f} / 100")

                st.caption(
                    f"**Predicted Class:** {top_info['emoji']} {top_info['full_name']} "
                    f"({top_code.upper()}) · **Risk Level:** {top_info['risk']}"
                )
                st.caption(
                    "Uncertainty Index represents normalized entropy across all 7 classes. "
                    "Lower values reflect higher model certainty and decisive separation."
                )

        with col_met2:
            second_idx = int(np.argsort(raw_preds)[::-1][1])
            second_code = CLASS_LABELS[second_idx]
            second_info = CLASS_INFO[second_code]
            second_conf = float(raw_preds[second_idx]) * 100

            with st.container(border=True):
                st.markdown("#### Runner-Up Prediction")
                st.metric(
                    label=f"{second_info['emoji']} {second_info['full_name']}",
                    value=f"{second_conf:.1f}%",
                    delta=f"-{margin:.1f}% vs top class",
                    delta_color="inverse",
                )
                st.caption(f"Category: {second_info['category']} · Risk: {second_info['risk']}")

        st.markdown("---")

        st.markdown("### 📊 Class Probability Distribution")

        probs_pct = [float(p) * 100 for p in raw_preds]
        labels_full = [CLASS_INFO[c]["full_name"] for c in CLASS_LABELS]

        fig_bar = px.bar(
            x=probs_pct,
            y=labels_full,
            orientation="h",
            labels={"x": "Probability (%)", "y": "Lesion Class"},
            color=CLASS_LABELS,
            color_discrete_map=HEALTHCARE_COLORS,
            text=[f"{p:.1f}%" for p in probs_pct],
        )

        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
            margin=dict(l=20, r=20, t=10, b=20),
            height=340,
            showlegend=False,
            xaxis=dict(range=[0, 100], gridcolor="rgba(226, 232, 240, 0.8)"),
            yaxis=dict(autorange="reversed"),
        )
        fig_bar.update_traces(textposition="outside", cliponaxis=False)

        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")

        st.markdown("### 🕸️ Multi-class Risk Signature")

        r_values = [float(p) * 100 for p in raw_preds]
        r_labels = [f"{CLASS_INFO[c]['emoji']} {c.upper()}" for c in CLASS_LABELS]

        r_values_closed = r_values + [r_values[0]]
        r_labels_closed = r_labels + [r_labels[0]]

        fig_radar = go.Figure()

        fig_radar.add_trace(go.Scatterpolar(
            r=r_values_closed,
            theta=r_labels_closed,
            fill="toself",
            fillcolor="rgba(15, 76, 129, 0.12)",
            line=dict(color="#0F4C81", width=2.5),
            name="Confidence Profile",
        ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True, range=[0, 100],
                    gridcolor="rgba(226, 232, 240, 0.8)", color="#64748B",
                ),
                angularaxis=dict(
                    gridcolor="rgba(226, 232, 240, 0.8)", color="#0F172A",
                ),
                bgcolor="rgba(255,255,255,0.7)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
            height=450,
            showlegend=False,
        )

        st.plotly_chart(fig_radar, use_container_width=True)

    else:
        st.info(
            "🧠 Upload or select a sample image in the **Diagnostic Scanner** tab "
            "to view Grad-CAM explainability and detailed analytics."
        )


# ═══════════════════════════════════════════════════════════════════
# TAB 3: LESION KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════
with tab_kb:
    st.markdown("### 📚 HAM10000 Skin Lesion Encyclopedia")
    st.markdown(
        "Clinical reference guide for the 7 skin lesion categories classified "
        "by the MobileNetV2 architecture."
    )

    search_filter = st.selectbox(
        "Filter by Risk Level:",
        ["All Risk Levels", "Benign", "Pre-cancerous", "Malignant"],
    )

    cols_kb = st.columns(2)
    idx = 0
    for code, info in CLASS_INFO.items():
        if search_filter != "All Risk Levels" and search_filter not in info["risk"]:
            continue

        with cols_kb[idx % 2]:
            with st.container(border=True):
                st.subheader(f"{info['emoji']} {info['full_name']} ({code.upper()})")
                st.caption(f"Category: {info['category']}  ·  Risk: {info['risk']}")
                st.write(info["description"])

                if "Malignant" in info["risk"]:
                    st.error(f"🩺 **Clinical Recommendation:** {info['action']}")
                elif "Pre-cancerous" in info["risk"]:
                    st.warning(f"🩺 **Clinical Recommendation:** {info['action']}")
                else:
                    st.info(f"🩺 **Clinical Recommendation:** {info['action']}")
            idx += 1

    st.markdown("---")
    st.markdown("### 🔍 ABCDE Melanoma Screening Protocol")
    st.caption(
        "Standardized clinical guide used by dermatologists and patients during self-examination to detect early melanocytic malignancy."
    )

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    with col_a:
        with st.container(border=True):
            st.markdown("## A")
            st.write("**Asymmetry**")
            st.caption("One half of the spot does not match the other half in shape.")
    with col_b:
        with st.container(border=True):
            st.markdown("## B")
            st.write("**Border**")
            st.caption("The edges are irregular, scalloped, ragged, or poorly defined.")
    with col_c:
        with st.container(border=True):
            st.markdown("## C")
            st.write("**Color**")
            st.caption("Color is not uniform; exhibits varying shades of tan, brown, black, red, or white.")
    with col_d:
        with st.container(border=True):
            st.markdown("## D")
            st.write("**Diameter**")
            st.caption("Spot is larger than 6mm across (about the size of a pencil eraser).")
    with col_e:
        with st.container(border=True):
            st.markdown("## E")
            st.write("**Evolving**")
            st.caption("The mole is changing in size, shape, elevation, color, or symptoms (itching/bleeding).")


# ═══════════════════════════════════════════════════════════════════
# TAB 4: MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════
with tab_model:
    st.markdown("### ⚙️ Model Architecture & Technical Specifications")

    st.markdown("#### 🔄 Inference Pipeline")
    pipe_cols = st.columns([1, 0.3, 1, 0.3, 1, 0.3, 1, 0.3, 1])
    with pipe_cols[0]:
        st.markdown(textwrap.dedent("""\
        <div class="pipeline-step">
            <div class="step-icon">📷</div>
            <div class="step-title">Input Image</div>
            <div class="step-detail">224 × 224 × 3</div>
        </div>
        """), unsafe_allow_html=True)
    with pipe_cols[1]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)
    with pipe_cols[2]:
        st.markdown(textwrap.dedent("""\
        <div class="pipeline-step">
            <div class="step-icon">🧠</div>
            <div class="step-title">MobileNetV2</div>
            <div class="step-detail">Feature Extraction</div>
        </div>
        """), unsafe_allow_html=True)
    with pipe_cols[3]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)
    with pipe_cols[4]:
        st.markdown(textwrap.dedent("""\
        <div class="pipeline-step">
            <div class="step-icon">📐</div>
            <div class="step-title">Global Pooling</div>
            <div class="step-detail">GAP (1280-dim)</div>
        </div>
        """), unsafe_allow_html=True)
    with pipe_cols[5]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)
    with pipe_cols[6]:
        st.markdown(textwrap.dedent("""\
        <div class="pipeline-step">
            <div class="step-icon">⚡</div>
            <div class="step-title">Classifier</div>
            <div class="step-detail">Dense(128) + Dropout</div>
        </div>
        """), unsafe_allow_html=True)
    with pipe_cols[7]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)
    with pipe_cols[8]:
        st.markdown(textwrap.dedent("""\
        <div class="pipeline-step">
            <div class="step-icon">🎯</div>
            <div class="step-title">Softmax Output</div>
            <div class="step-detail">7 Class Probabilities</div>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("---")

    col_m1, col_m2 = st.columns([1, 1], gap="large")

    with col_m1:
        with st.container(border=True):
            st.subheader("🧠 MobileNetV2 Neural Network")
            st.write(
                "Leverages **MobileNetV2**, an efficient convolutional neural network "
                "incorporating inverted residual bottlenecks and depthwise separable convolutions."
            )
            st.markdown("""\
- **Pre-training:** ImageNet Weights (1.4M images, 1000 classes)
- **Transfer Mode:** Frozen feature extraction (2.26M frozen params)
- **Input Pipeline:** Resized to 224 × 224 × 3, scaled to [−1, 1]
- **Feature Maps:** 154 layers → 7 × 7 × 1280 feature output
- **Classifier Head:** Global Avg Pooling → Dense(128) → Dropout → Dense(7)
- **Activation:** Softmax (multi-class probability distribution)
- **Trainable Parameters:** 164,871 (classifier head only)
- **Total Parameters:** 2,752,599
""")

    with col_m2:
        with st.container(border=True):
            st.subheader("📊 HAM10000 Dataset")
            st.write(
                "Trained on the *Human Against Machine with 10,000 training images* "
                "(HAM10000) dataset collected by ViDIR at Medical University of Vienna."
            )
            st.markdown("""\
- **Total Images:** 10,015 dermoscopic captures
- **Classes:** 7 diagnostic categories
- **Ground Truth:** Histopathology (>50%), expert consensus & confocal microscopy
- **Modalities:** Polarized & non-polarized dermoscopy
- **Imbalance Handling:** Class-weighted cross-entropy loss
- **Model Selection:** Based on melanoma recall (clinical priority)
- **Explainability:** Grad-CAM from final convolutional layer
""")

    with st.container(border=True):
        st.subheader("🔬 Explainability: Grad-CAM")
        st.write(
            "**Gradient-weighted Class Activation Mapping (Grad-CAM)** visualizes "
            "model attention by analyzing gradients of the target class score flowing into "
            "the final convolutional layer (MobileNetV2 `Conv_1`, 7×7×1280)."
        )
        st.markdown("""\
- **Method:** Compute gradient of target class score w.r.t. Conv_1 feature maps
- **Aggregation:** Spatial global average pooling of gradients → channel weights
- **Activation Map:** Weighted sum of feature maps + ReLU activation
- **Visualization:** Jet colormap overlay composite (matplotlib + PIL)
- **Purpose:** Transparency, clinical validation, and interpretability
""")


# ═══════════════════════════════════════════════════════════════════
# TAB 5: SKIN CARE & PREVENTION (Supporting Healthcare Page)
# ═══════════════════════════════════════════════════════════════════
with tab_care:
    st.markdown("### 💡 Skin Care, Health & Preventive Dermatology")
    st.markdown(
        "*Healthy Skin. Happier You.* — Evidence-based proactive guidance for maintaining "
        "dermal health and minimizing ultraviolet skin damage."
    )

    col_care1, col_care2 = st.columns(2, gap="medium")

    with col_care1:
        st.markdown(textwrap.dedent("""\
        <div class="prevention-card">
            <div class="prevention-title">☀️ Sun Protection & UV Defense</div>
            <p class="prevention-text">
                Ultraviolet radiation is the primary modifiable risk factor for skin cancers.
                Apply broad-spectrum sunscreen (SPF 30 or higher) daily, reapplying every 2 hours
                or after swimming/sweating. Seek shade during peak UV intensity hours (10:00 AM – 4:00 PM),
                and wear UV-blocking clothing, wide-brimmed hats, and sunglasses.
            </p>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(textwrap.dedent("""\
        <div class="prevention-card">
            <div class="prevention-title">💧 Hydration & Barrier Restoration</div>
            <p class="prevention-text">
                A healthy skin moisture barrier protects against environmental irritants and micro-tears.
                Use fragrance-free moisturizers containing ceramides, hyaluronic acid, or squalane.
                Apply immediately after showering while skin remains slightly damp to lock in vital hydration.
            </p>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(textwrap.dedent("""\
        <div class="prevention-card">
            <div class="prevention-title">🧼 Gentle Daily Cleansing</div>
            <p class="prevention-text">
                Avoid harsh physical scrubs and high-pH soaps that disrupt the natural acid mantle.
                Opt for mild, non-comedogenic, pH-balanced cleansers and use lukewarm rather than hot water
                to prevent stripping beneficial natural lipids.
            </p>
        </div>
        """), unsafe_allow_html=True)

    with col_care2:
        st.markdown(textwrap.dedent("""\
        <div class="prevention-card">
            <div class="prevention-title">🔍 Monthly Skin Self-Examinations</div>
            <p class="prevention-text">
                Conduct monthly full-body skin self-exams in a well-lit room with full-length and hand mirrors.
                Systematically check all areas, including palms, soles, between toes, under nails, and scalp.
                Use the ABCDE criteria to spot evolving or atypical lesions early.
            </p>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(textwrap.dedent("""\
        <div class="prevention-card">
            <div class="prevention-title">👨‍⚕️ When to Consult a Dermatologist</div>
            <p class="prevention-text">
                Seek professional clinical evaluation immediately if you notice:
                <br>• Any sore that does not heal within 3-4 weeks.
                <br>• A spot that bleeds, oozes, itches, or becomes painful.
                <br>• Rapid change in size, shape, or color of an existing mole.
                <br>• An "ugly duckling" lesion that looks distinctly different from all your other spots.
            </p>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(textwrap.dedent("""\
        <div class="prevention-card" style="border-left: 3px solid #0D9488;">
            <div class="prevention-title">🌿 Lifestyle & Cellular Health</div>
            <p class="prevention-text">
                Support skin resilience from within by prioritizing antioxidant-rich nutrition (vitamins C & E, polyphenols),
                adequate sleep for cellular repair, avoiding tobacco use, and minimizing chronic psychological stress.
            </p>
        </div>
        """), unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 6: CONTACT & PROJECT INFORMATION (Supporting Section)
# ═══════════════════════════════════════════════════════════════════
with tab_contact:
    st.markdown("### 📩 Contact & Project Information")
    st.markdown("Information regarding the SkinScan AI research platform, developer contact, and clinical collaboration.")

    col_cnt1, col_cnt2 = st.columns([1.1, 1], gap="large")

    with col_cnt1:
        with st.container(border=True):
            st.markdown("#### 🔬 About the Project")
            st.write(
                "**SkinScan AI** is an AI-assisted dermatology research project developed to demonstrate "
                "how transfer learning with deep convolutional neural networks (MobileNetV2) and explainable AI "
                "(Grad-CAM) can assist clinical workflows in categorizing dermoscopic lesions."
            )
            st.markdown("""\
- **Lead Developer:** Om Mathur
- **Domain:** Clinical AI & Dermoscopic Image Analysis
- **Dataset:** HAM10000 (ViDIR, Medical University of Vienna)
- **Model Framework:** TensorFlow / Keras & Streamlit
- **Brand Motto:** *"Healthy Skin. Happier You."*
""")

        with st.container(border=True):
            st.markdown("#### 💡 Clinical Research Collaboration & Feedback")
            st.write(
                "Feedback from dermatologists, clinicians, and machine learning researchers is welcome. "
                "For inquiries regarding research replication, feature requests, or technical evaluation, "
                "please connect via the project repository or developer channels."
            )

    with col_cnt2:
        with st.container(border=True):
            st.markdown("#### 📖 Academic References")
            st.markdown("""\
1. **HAM10000 Dataset:**
   *Tschandl, P., Rosendahl, C. & Kittler, H.* The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci Data* 5, 180161 (2018).

2. **MobileNetV2:**
   *Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. & Chen, L. C.* MobileNetV2: Inverted Residuals and Linear Bottlenecks. *IEEE CVPR* (2018).

3. **Grad-CAM:**
   *Selvaraju, R. R. et al.* Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *IEEE ICCV* (2017).
""")

        with st.container(border=True):
            st.markdown("#### 🛡️ Compliance & Safety Notice")
            st.caption(
                "SkinScan AI is an investigational software prototype designed strictly for clinical research, "
                "education, and diagnostic demonstration. It is not an FDA-cleared or CE-marked medical device. "
                "It is not intended to replace formal diagnostic consultation by licensed medical professionals."
            )


# ─── FOOTER ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown(textwrap.dedent("""\
<div class="app-footer">
    <div class="footer-motto">"Healthy Skin. Happier You."</div>
    <div><strong>SkinScan AI</strong> · Developed by <strong>Om Mathur</strong> · AI Healthcare Research Platform</div>
    <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.35rem;">
        Medical Disclaimer: Developed strictly for educational and clinical research demonstration.
        Not intended for primary clinical diagnosis or treatment planning. Always consult a certified dermatologist.
    </div>
</div>
"""), unsafe_allow_html=True)
