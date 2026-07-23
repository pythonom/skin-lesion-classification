"""
SkinScan AI Pro – Advanced Dermoscopic Intelligence System
Uses MobileNetV2 Deep Feature Extraction trained on the HAM10000 dataset
for 7-class Skin Cancer & Lesion Classification.
Developed by Om Mathur.
"""

import os
import textwrap
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
import tensorflow as tf

# ─── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="SkinScan AI Pro – Dermoscopic Intelligence System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Class Metadata & Ontology ────────────────────────────────────
CLASS_LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_INFO = {
    "akiec": {
        "full_name": "Actinic Keratoses / Intraepithelial Carcinoma",
        "risk": "Pre-cancerous",
        "color": "#ff9100",
        "emoji": "⚠️",
        "category": "Keratinocyte Lesion",
        "description": "Rough, scaly patches on sun-damaged skin. Considered precancerous as they can evolve into invasive Squamous Cell Carcinoma (SCC) if left untreated.",
        "action": "Schedule a dermatologist consultation within 2-4 weeks for evaluation and potential cryotherapy or topical field treatment.",
    },
    "bcc": {
        "full_name": "Basal Cell Carcinoma",
        "risk": "Malignant",
        "color": "#ff5252",
        "emoji": "🔴",
        "category": "Non-Melanoma Skin Cancer",
        "description": "The most prevalent form of skin cancer. Arises from basal cells in the lower epidermis. Slow-growing, locally invasive, but rarely metastasizes.",
        "action": "Urgent dermatological assessment required for biopsy and surgical excision or Mohs micrographic surgery.",
    },
    "bkl": {
        "full_name": "Benign Keratosis-like Lesions",
        "risk": "Benign",
        "color": "#00e676",
        "emoji": "🟢",
        "category": "Benign Epithelial Tumor",
        "description": "Includes seborrheic keratoses, solar lentigines, and lichen planus-like keratoses. Non-cancerous, waxy, or pigmented growths common with aging.",
        "action": "Generally harmless. Clinical monitoring recommended if lesion changes color, bleeds, or causes discomfort.",
    },
    "df": {
        "full_name": "Dermatofibroma",
        "risk": "Benign",
        "color": "#00e676",
        "emoji": "🟢",
        "category": "Benign Fibrous Histiocytoma",
        "description": "Common benign dermal nodule, often occurring on lower limbs. Characterized by the 'dimple sign' upon lateral compression.",
        "action": "No medical intervention needed unless symptomatic or cosmetically undesirable.",
    },
    "mel": {
        "full_name": "Melanoma",
        "risk": "Malignant (High Risk)",
        "color": "#ff1744",
        "emoji": "🚨",
        "category": "Melanocytic Malignancy",
        "description": "The most aggressive form of skin cancer arising from melanocytes. Can rapidly metastasize via lymphatic and vascular channels if not caught early.",
        "action": "CRITICAL: Immediate emergency dermatologist consultation and excisional biopsy strongly advised.",
    },
    "nv": {
        "full_name": "Melanocytic Nevi (Mole)",
        "risk": "Benign",
        "color": "#00e676",
        "emoji": "🟢",
        "category": "Benign Melanocytic Proliferation",
        "description": "Common benign moles formed by organized clusters of melanocytes. Symmetric, uniform borders, and even coloration.",
        "action": "Normal skin variation. Track with routine skin self-exams using the ABCDE melanoma protocol.",
    },
    "vasc": {
        "full_name": "Vascular Lesions",
        "risk": "Benign",
        "color": "#00b0ff",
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

# ─── Custom CSS (Emerald Cyber Glassmorphism & Outfit Font) ────────
st.html(textwrap.dedent("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    h1, h2, h3, .header-title {
        font-family: 'Space Grotesk', 'Outfit', sans-serif;
    }

    /* Main background */
    .stApp {
        background: radial-gradient(circle at 50% -20%, #132238 0%, #070c14 60%, #04070d 100%);
        color: #f1f5f9;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(11, 19, 32, 0.9);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid rgba(0, 230, 118, 0.15);
    }

    /* Glass Header Banner */
    .glass-header {
        background: rgba(13, 22, 38, 0.75);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1px solid rgba(0, 230, 118, 0.3);
        border-radius: 24px;
        padding: 2.2rem 1.8rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 12px 40px 0 rgba(0, 230, 118, 0.12);
        position: relative;
        overflow: hidden;
    }
    .header-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00e676 0%, #00b0ff 50%, #b388ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
        letter-spacing: -1px;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
    }
    .dev-badge {
        display: inline-block;
        background: rgba(0, 230, 118, 0.12);
        border: 1px solid rgba(0, 230, 118, 0.35);
        color: #00e676;
        border-radius: 20px;
        padding: 0.35rem 1rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.8rem;
    }

    /* Metric Badge */
    .metric-pill {
        background: rgba(10, 18, 30, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 30px;
        padding: 0.45rem 1.1rem;
        font-size: 0.85rem;
        color: #cbd5e1;
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Custom Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: rgba(11, 19, 32, 0.7);
        padding: 8px;
        border-radius: 16px;
        border: 1px solid rgba(0, 230, 118, 0.12);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 10px 22px;
        font-weight: 600;
        color: #94a3b8;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00e676 0%, #00b0ff 100%) !important;
        color: #070c14 !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 18px rgba(0, 230, 118, 0.4);
    }

    /* Container Styling */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 25, 42, 0.6);
        border-radius: 18px !important;
        border: 1px solid rgba(0, 230, 118, 0.2) !important;
    }

    /* Hide Streamlit brand */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
"""))


# ─── Model Loader & Preprocessing ─────────────────────────────────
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


# ─── SIDEBAR DESIGN ───────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 SkinScan AI")
    st.caption("MobileNetV2 Lesion Intelligence System")

    st.markdown("### ⚙️ System Controls")
    use_sample = st.checkbox("🧪 Load Demo Sample Image", value=False)
    sample_choice = None
    if use_sample:
        sample_choice = st.selectbox("Select Sample Lesion:", list(SAMPLE_IMAGES.keys()))

    confidence_threshold = st.slider(
        "Confidence Alert Threshold (%)",
        min_value=10,
        max_value=90,
        value=40,
        help="Flag warnings if top prediction confidence falls below this threshold.",
    )

    st.markdown("---")
    st.markdown("### 📊 System Specs")
    st.markdown("""
    - **Base Model**: `MobileNetV2`
    - **Feature Transfer**: Pre-trained ImageNet
    - **Dataset**: HAM10000 (10,015 images)
    - **Input Size**: `224 x 224 x 3`
    - **Target Classes**: `7 Lesion Types`
    """)

    st.markdown("---")
    st.info("💡 **Pro Tip:** For best diagnostic accuracy, use high-resolution dermoscopic images with clear lighting and minimal hair occlusion.")


# ─── MAIN HEADER (GLASSMORPHISM) ──────────────────────────────────
st.html(textwrap.dedent("""
<div class="glass-header">
    <div class="header-title">SkinScan AI Pro</div>
    <div class="header-subtitle">Deep Learning Dermoscopic Skin Lesion Classifier & Clinical Intelligence System</div>
    <div class="dev-badge">👨‍💻 Developed by <b>Om Mathur</b></div>
    <div style="margin-top: 1.2rem; display: flex; justify-content: center; gap: 0.8rem; flex-wrap: wrap;">
        <span class="metric-pill">⚡ Real-time MobileNetV2</span>
        <span class="metric-pill">🎯 7 HAM10000 Lesion Categories</span>
        <span class="metric-pill">🛡️ Automated Risk Profiling</span>
    </div>
</div>
"""))

# ─── TABS LAYOUT ──────────────────────────────────────────────────
tab_scan, tab_analytics, tab_kb, tab_model = st.tabs([
    "🔬 Diagnostic Scanner",
    "📊 Deep Analytics & Radar",
    "📖 Medical Knowledge Base",
    "⚙️ Model Architecture",
])

# Determine active image source
active_image = None
active_image_name = None

with tab_scan:
    col_up1, col_up2 = st.columns([1.2, 1], gap="medium")

    with col_up1:
        st.markdown("#### 📤 Upload Dermoscopic Image")
        uploaded_file = st.file_uploader(
            "Drag & drop skin image or click to upload",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supports high-resolution dermatological photos and dermoscopy captures.",
        )

    with col_up2:
        st.markdown("#### 💡 Quick Guidance")
        st.markdown("""
        1. **Upload** a clear image or enable **Demo Sample Image** in the sidebar.
        2. Our **MobileNetV2 network** extracts feature maps and computes softmax probabilities across 7 lesion classes.
        3. Review **Risk Assessment**, **Confidence Metrics**, and **Clinical Action Recommendations**.
        """)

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

        # Run Prediction
        with st.spinner("🧠 Extracting deep features & running inference..."):
            model = load_keras_model()
            processed_tensor = preprocess_image(active_image)
            raw_preds = model.predict(processed_tensor, verbose=0)[0]

        top_idx = int(np.argmax(raw_preds))
        top_code = CLASS_LABELS[top_idx]
        top_conf = float(raw_preds[top_idx]) * 100
        top_info = CLASS_INFO[top_code]

        # Calculate entropy / margin metric
        sorted_probs = np.sort(raw_preds)[::-1]
        top1_prob = sorted_probs[0]
        top2_prob = sorted_probs[1]
        margin = (top1_prob - top2_prob) * 100

        # Display Scanner Interface (Left: Image + Overlay, Right: Native Diagnosis Container)
        c_left, c_right = st.columns([1, 1.3], gap="large")

        with c_left:
            st.markdown("##### 🔍 Scanned Image Preview")
            st.image(active_image, caption=f"Source: {active_image_name}", width="stretch")

            with st.container(border=True):
                st.write(f"📏 **Original Size:** {active_image.size[0]} x {active_image.size[1]} px")
                st.write(f"🎨 **Color Mode:** {active_image.mode}")
                st.write("📐 **Model Input Rescale:** 224 x 224 px")

        with c_right:
            st.markdown("##### 🩺 AI Diagnostic Assessment")

            # Native Streamlit Bordered Container - 100% immune to HTML leak bugs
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

                # Metrics & Progress
                st.metric(
                    label="Prediction Confidence",
                    value=f"{top_conf:.1f}%",
                    delta=f"+{margin:.1f}% vs 2nd choice",
                )
                st.progress(min(max(float(top_conf / 100.0), 0.0), 1.0))

                st.write(f"**Clinical Summary:** {top_info['description']}")

                if "Malignant" in top_info["risk"]:
                    st.error(f"💡 **Recommended Action:** {top_info['action']}")
                elif "Pre-cancerous" in top_info["risk"]:
                    st.warning(f"💡 **Recommended Action:** {top_info['action']}")
                else:
                    st.info(f"💡 **Recommended Action:** {top_info['action']}")

            if top_conf < confidence_threshold:
                st.warning(f"⚠️ **Low Confidence Alert**: Top prediction confidence ({top_conf:.1f}%) is below your threshold of {confidence_threshold}%. Additional clinical evaluation is advised.")

        # Interactive Probability Bar Chart
        st.markdown("---")
        st.markdown("#### 📊 Full Class Probability Distribution")

        probs_pct = [float(p) * 100 for p in raw_preds]
        labels_full = [CLASS_INFO[c]["full_name"] for c in CLASS_LABELS]

        fig_bar = px.bar(
            x=probs_pct,
            y=labels_full,
            orientation="h",
            labels={"x": "Probability (%)", "y": "Lesion Class"},
            color=CLASS_LABELS,
            color_discrete_map={c: CLASS_INFO[c]["color"] for c in CLASS_LABELS},
            text=[f"{p:.1f}%" for p in probs_pct],
        )

        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Outfit", color="#cbd5e1"),
            margin=dict(l=20, r=20, t=10, b=20),
            height=340,
            showlegend=False,
            xaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(autorange="reversed"),
        )
        fig_bar.update_traces(textposition="outside", cliponaxis=False)

        st.plotly_chart(fig_bar, width="stretch")

    else:
        st.info("👆 Please upload an image above or check 'Load Demo Sample Image' in the sidebar to begin analysis.")


# ─── TAB 2: DEEP ANALYTICS & RADAR ────────────────────────────────
with tab_analytics:
    if active_image is not None and 'raw_preds' in locals():
        st.markdown("### 🕸️ Multi-class Risk Signature (Radar Analysis)")

        r_values = [float(p) * 100 for p in raw_preds]
        r_labels = [f"{CLASS_INFO[c]['emoji']} {c.upper()}" for c in CLASS_LABELS]

        r_values_closed = r_values + [r_values[0]]
        r_labels_closed = r_labels + [r_labels[0]]

        fig_radar = go.Figure()

        fig_radar.add_trace(go.Scatterpolar(
            r=r_values_closed,
            theta=r_labels_closed,
            fill='toself',
            fillcolor='rgba(0, 230, 118, 0.25)',
            line=dict(color='#00e676', width=3),
            name="Confidence Profile",
        ))

        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.1)", color="#94a3b8"),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)", color="#f8fafc"),
                bgcolor="rgba(11, 19, 32, 0.5)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Outfit", color="#cbd5e1"),
            height=450,
            showlegend=False,
        )

        c_rad1, c_rad2 = st.columns([1.2, 1], gap="large")
        with c_rad1:
            st.plotly_chart(fig_radar, width="stretch")

        with c_rad2:
            st.markdown("#### 📈 Statistical Risk Breakdown")

            epsilon = 1e-12
            probs_norm = raw_preds / np.sum(raw_preds)
            entropy = -np.sum(probs_norm * np.log2(probs_norm + epsilon))
            max_entropy = np.log2(len(CLASS_LABELS))
            uncertainty_index = (entropy / max_entropy) * 100

            with st.container(border=True):
                st.subheader("Prediction Uncertainty Metrics")
                st.metric("Top Class Confidence", f"{top_conf:.2f}%")
                st.metric("Margin to 2nd Choice", f"+{margin:.2f}%")
                st.metric("Model Uncertainty Index", f"{uncertainty_index:.1f} / 100")
                st.caption(f"Primary Risk Level: {top_info['risk']}")
    else:
        st.info("💡 Upload or select a sample image in the Diagnostic Scanner tab to view deep radar analytics.")


# ─── TAB 3: MEDICAL KNOWLEDGE BASE ───────────────────────────────
with tab_kb:
    st.markdown("### 📖 HAM10000 Skin Lesion Encyclopedia")
    st.markdown("Detailed clinical overview of the 7 skin lesion types classified by our MobileNetV2 architecture.")

    search_filter = st.selectbox("Filter by Risk Level:", ["All Risk Levels", "Benign", "Pre-cancerous", "Malignant"])

    cols_kb = st.columns(2)
    idx = 0
    for code, info in CLASS_INFO.items():
        if search_filter != "All Risk Levels" and search_filter not in info["risk"]:
            continue

        with cols_kb[idx % 2]:
            with st.container(border=True):
                st.subheader(f"{info['emoji']} {info['full_name']} ({code.upper()})")
                st.caption(f"Category: {info['category']} | Risk: {info['risk']}")
                st.write(info['description'])
                st.info(f"🩺 **Clinical Recommendation:** {info['action']}")
            idx += 1

    st.markdown("---")
    st.markdown("### 🔍 ABCDE Melanoma Self-Check Protocol")

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    with col_a:
        with st.container(border=True):
            st.markdown("## A")
            st.write("**Asymmetry**")
            st.caption("One half of the mole does not match the other half.")
    with col_b:
        with st.container(border=True):
            st.markdown("## B")
            st.write("**Border**")
            st.caption("Edges are irregular, ragged, notched, or blurred.")
    with col_c:
        with st.container(border=True):
            st.markdown("## C")
            st.write("**Color**")
            st.caption("Uneven shades of brown, black, red, white, or blue.")
    with col_d:
        with st.container(border=True):
            st.markdown("## D")
            st.write("**Diameter**")
            st.caption("Greater than 6mm (approx. pencil eraser size).")
    with col_e:
        with st.container(border=True):
            st.markdown("## E")
            st.write("**Evolving**")
            st.caption("Mole changes in size, shape, color, or symptoms.")


# ─── TAB 4: MODEL ARCHITECTURE ────────────────────────────────────
with tab_model:
    st.markdown("### ⚙️ Deep Learning Pipeline Specs")

    col_m1, col_m2 = st.columns([1, 1], gap="large")

    with col_m1:
        with st.container(border=True):
            st.subheader("🧠 MobileNetV2 Neural Network")
            st.write("Our core architecture leverages **MobileNetV2**, lightweight inverted residual bottleneck layers with depthwise separable convolutions for high feature extraction efficiency.")
            st.markdown("""
            - **Pre-training:** ImageNet Weights
            - **Input Pipeline:** Resized to 224 x 224 x 3, normalized to [-1, 1]
            - **Feature Extraction:** Bottleneck Conv Blocks
            - **Classifier Head:** Global Average Pooling + Fully Connected Dense Softmax Head
            """)

    with col_m2:
        with st.container(border=True):
            st.subheader("📊 HAM10000 Dataset Benchmark")
            st.write("Trained on the *Human Against Machine with 10,000 training images* (HAM10000) dataset collected by ViDIR at Medical University of Vienna.")
            st.markdown("""
            - **Total Benchmark Images:** 10,015 dermoscopic captures
            - **Ground Truth:** Histopathology (>50%), Consensus & Confocal Micro.
            - **Modalities:** Polarized & Non-polarized dermoscopy
            """)


# ─── FOOTER & COPYRIGHT ───────────────────────────────────────────
st.markdown("---")
with st.container(border=True):
    st.markdown("<h4 style='text-align: center; color: #00e676;'>© 2026 SkinScan AI Pro | Designed & Developed by <span style='color: #00b0ff; text-decoration: underline;'>Om Mathur</span></h4>", unsafe_allow_html=True)
    st.caption("⚠️ **Medical Disclaimer:** SkinScan AI Pro is developed strictly for educational, clinical research, and demonstration purposes. It is not an FDA-approved medical diagnostic device. Always consult a certified dermatologist for professional medical advice.")
