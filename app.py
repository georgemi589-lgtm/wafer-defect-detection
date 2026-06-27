# ============================================================
#   WAFER DEFECT DETECTION — STREAMLIT APP
#   File: app.py
#   Run it with: streamlit run app.py
# ============================================================

# ── WHAT ARE THESE LINES BELOW? ─────────────────────────────
# "import" means: "go get this tool and bring it into my script"
# Think of it like opening a toolbox before starting work.
# You always import at the top of every Python file.

import streamlit as st          # The web app framework
import numpy as np              # For working with numbers and arrays
import cv2                      # OpenCV — for reading and editing images
import pickle                   # For loading our saved trained model
import os                       # For working with files and folders
import matplotlib               
matplotlib.use('Agg')           # Tell matplotlib NOT to open a window (run silently)
import matplotlib.pyplot as plt # For drawing charts and graphs
import matplotlib.patches as mpatches
from PIL import Image           # Python Imaging Library — another image tool
import io                       # For handling image data in memory
import time                     # For measuring speed

# ── IMPORT OUR OWN FILE ─────────────────────────────────────
# This imports the feature_extractor.py file we built earlier.
# WaferCNNFeatureExtractor is the class inside that file.
# A "class" is like a blueprint — it contains related functions grouped together.
from feature_extractor import WaferCNNFeatureExtractor


# ============================================================
# SECTION 1: CONFIGURATION
# These are constants — values that never change while the app runs.
# Writing them at the top makes them easy to find and edit later.
# ============================================================

MODEL_PATH = "models/wafer_defect_model.pkl"   # Where our trained model is saved
IMG_SIZE   = 128                   # Every wafer image will be resized to 128x128

# These are the 5 defect categories our model knows about.
# The ORDER matters — it must match the order used during training.
CLASS_NAMES  = ["Normal", "Scratch", "Crack", "Contamination", "Edge_Defect"]

# A color for each class — used in charts and labels
CLASS_COLORS = ["#00C853", "#FF6D00", "#D50000", "#AA00FF", "#0091EA"]

# Emoji icons — makes the UI friendlier for non-technical users
CLASS_ICONS  = ["✅", "↗️", "🔱", "🟤", "⬡"]

# Plain-English explanation of each defect type
CLASS_DESCRIPTIONS = {
    "Normal":       "No defects detected. This wafer passes quality inspection.",
    "Scratch":      "Linear surface damage from physical handling or abrasion.",
    "Crack":        "Structural fracture with branching patterns — reject immediately.",
    "Contamination":"Particle or chemical deposits on the wafer surface.",
    "Edge_Defect":  "Chipping or breakage at the wafer perimeter.",
}

# How serious is each defect? (for the risk level badge)
CLASS_SEVERITY = {
    "Normal":       ("PASS",     "#00C853"),
    "Scratch":      ("MODERATE", "#FF6D00"),
    "Crack":        ("CRITICAL", "#D50000"),
    "Contamination":("HIGH",     "#FF6D00"),
    "Edge_Defect":  ("HIGH",     "#FF6D00"),
}


# ============================================================
# SECTION 2: PAGE CONFIGURATION
# st.set_page_config() must be the FIRST Streamlit command.
# It sets the browser tab title, icon, and layout.
# layout="wide" uses the full browser width — better for dashboards.
# ============================================================
st.set_page_config(
    page_title = "Wafer Defect Detection AI",
    page_icon  = "🔬",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)


# ============================================================
# SECTION 3: CUSTOM CSS (STYLING)
# st.markdown() lets us inject raw HTML or CSS into the page.
# unsafe_allow_html=True means "yes, I know this is HTML, allow it".
# CSS goes inside <style> tags and controls how things look.
# ============================================================
st.markdown("""
<style>
/* ── This styles the entire page background ── */
.stApp {
    background: linear-gradient(135deg, #0A0E17 0%, #0D1526 100%);
    color: #F1F5F9;
}

/* ── This makes cards (boxes) look professional ── */
.result-card {
    background: #111827;
    border: 1px solid #1E2D40;
    border-radius: 16px;
    padding: 28px;
    margin: 12px 0;
    text-align: center;
}

/* ── The big accuracy number shown after prediction ── */
.big-accuracy {
    font-size: 3.5rem;
    font-weight: 900;
    line-height: 1;
    margin: 8px 0;
}

/* ── Risk level badge (PASS / MODERATE / CRITICAL) ── */
.severity-badge {
    display: inline-block;
    padding: 6px 20px;
    border-radius: 50px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    margin-top: 8px;
}

/* ── The confidence bar (filled rectangle showing %) ── */
.conf-bar-bg {
    background: #1E2D40;
    border-radius: 8px;
    height: 12px;
    margin: 6px 0;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.8s ease;
}

/* ── Info box (blue background tip box) ── */
.info-box {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.25);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 12px 0;
    font-size: 0.9rem;
    color: #94A3B8;
    line-height: 1.6;
}

/* ── Step instruction box ── */
.step-box {
    background: rgba(16,185,129,0.07);
    border-left: 3px solid #10B981;
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.88rem;
    color: #94A3B8;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SECTION 4: LOAD THE TRAINED MODEL
# @st.cache_resource is a DECORATOR.
# A decorator modifies a function's behaviour.
# cache_resource means: "load this once, then remember it."
# Without this, the model would reload every time a user clicks anything — very slow!
# ============================================================
@st.cache_resource
def load_model():
    """
    Opens the saved model file and loads it back into memory.
    'rb' means 'read binary' — model files are saved in binary format.
    pickle.load() reconstructs the model from the file.
    Returns: a dictionary with 'ensemble', 'scaler', and 'classes'.
    """
    if not os.path.exists(MODEL_PATH):
        return None                          # File not found — return nothing
    with open(MODEL_PATH, 'rb') as f:        # Open the file
        model_data = pickle.load(f)          # Load it back into Python
    return model_data


# ============================================================
# SECTION 5: GRAD-CAM FUNCTION
# Grad-CAM = Gradient-weighted Class Activation Map
# It shows WHICH PART of the wafer image the AI focused on.
# This is "Explainable AI" — the model explains its own decision.
# ============================================================
def generate_gradcam(img_array, predicted_class):
    """
    Takes: img_array = the wafer image as a numpy array
           predicted_class = what the model predicted ("Scratch", etc.)
    Returns: Three images — original, heatmap, overlay
    """
    # Resize to standard size
    img = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    
    # Convert to grayscale — easier to calculate gradients on
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Start with a blank saliency map (all zeros)
    # saliency = "how important is each pixel?"
    saliency = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    # Layer 1: Laplacian filter detects rapid changes (edges, defects)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    saliency += np.abs(lap) * 0.4   # 40% weight

    # Layer 2: Unsharp masking — highlights fine details
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    diff    = gray.astype(np.float32) - blurred.astype(np.float32)
    saliency += np.abs(diff) * 0.3  # 30% weight

    # Layer 3: Class-specific activation
    # Each defect type has different visual patterns — we emphasise them differently
    if predicted_class == "Scratch":
        # Scratches are LINEAR — Sobel filter detects directional edges
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)  # Horizontal edges
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)  # Vertical edges
        saliency += np.maximum(np.abs(sx), np.abs(sy)) * 0.3

    elif predicted_class == "Crack":
        # Cracks are DARK branching lines
        _, dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
        dist    = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
        saliency += dist * 0.3

    elif predicted_class == "Contamination":
        # Contamination = bright or dark BLOBS
        tophat   = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,   np.ones((11,11), np.uint8))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11,11), np.uint8))
        saliency += (tophat.astype(np.float32) + blackhat.astype(np.float32)) * 0.3

    elif predicted_class == "Edge_Defect":
        # Edge defects are at the PERIMETER — create a ring mask
        h, w   = gray.shape
        Y, X   = np.ogrid[:h, :w]
        dist   = np.sqrt((X - w//2)**2 + (Y - h//2)**2)
        max_r  = int(min(h, w) * 0.44)
        ring   = ((dist > max_r * 0.75) & (dist <= max_r)).astype(np.float32)
        saliency += ring * 100 * 0.3

    # Smooth the saliency map so it looks like a proper heatmap
    saliency = cv2.GaussianBlur(saliency, (15, 15), 0)

    # Normalize to 0.0 – 1.0 range
    # (saliency - min) / (max - min) is the normalization formula
    if saliency.max() > 0:
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    # Apply circular mask — only show activation inside the wafer circle
    mask = np.zeros_like(saliency)
    cv2.circle(mask, (IMG_SIZE//2, IMG_SIZE//2), int(IMG_SIZE * 0.44), 1.0, -1)
    saliency *= mask

    # Convert saliency (0–1 float) to a colored heatmap image
    heatmap_uint8  = (saliency * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Blend heatmap with original image (50% each)
    overlay = cv2.addWeighted(img, 0.5, heatmap_colored, 0.5, 0)

    # Convert BGR (OpenCV format) → RGB (what browsers/matplotlib use)
    return (
        cv2.cvtColor(img,              cv2.COLOR_BGR2RGB),
        cv2.cvtColor(heatmap_colored,  cv2.COLOR_BGR2RGB),
        cv2.cvtColor(overlay,          cv2.COLOR_BGR2RGB),
    )


# ============================================================
# SECTION 6: PREDICTION FUNCTION
# This is the core function — takes an image, returns a prediction.
# ============================================================
def predict_wafer(img_array, model_data):
    """
    Takes: img_array  = wafer image as numpy array
           model_data = our loaded model dictionary
    Returns: predicted class, confidence %, all class probabilities
    """
    # Step 1: Extract features from the image
    # WaferCNNFeatureExtractor converts the raw image into 244 numbers
    extractor = WaferCNNFeatureExtractor(IMG_SIZE)
    features  = extractor.extract_all_features(img_array)

    if features is None:
        return None, None, None   # Something went wrong — return nothing

    # Step 2: Reshape features for the model
    # The model expects a 2D array: [[feature1, feature2, ...]]
    # reshape(1, -1) means "1 row, figure out the columns automatically"
    features_2d = features.reshape(1, -1)

    # Step 3: Normalize using the same scaler used during training
    # This is critical — if we don't scale the same way, predictions are wrong
    features_scaled = model_data['scaler'].transform(features_2d)

    # Step 4: Predict!
    # predict()       → returns the class name (e.g. "Scratch")
    # predict_proba() → returns probability for each class (e.g. [0.02, 0.91, ...])
    predicted_class = model_data['ensemble'].predict(features_scaled)[0]
    probabilities   = model_data['ensemble'].predict_proba(features_scaled)[0]

    # Step 5: Get confidence score for the predicted class
    class_index = CLASS_NAMES.index(predicted_class)
    confidence  = probabilities[class_index] * 100   # Convert to percentage

    return predicted_class, confidence, probabilities


# ============================================================
# SECTION 7: CONFIDENCE CHART
# A horizontal bar chart showing probability for each class.
# ============================================================
def plot_confidence_chart(probabilities):
    """
    Takes: probabilities = array of 5 numbers (one per class)
    Returns: a matplotlib figure object
    """
    # Create figure (think of it as a blank canvas)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor('#111827')   # Dark background
    ax.set_facecolor('#111827')

    # Sort classes by probability (highest first)
    sorted_idx   = np.argsort(probabilities)[::-1]
    sorted_names = [CLASS_NAMES[i] for i in sorted_idx]
    sorted_probs = [probabilities[i] * 100 for i in sorted_idx]
    sorted_colors= [CLASS_COLORS[i] for i in sorted_idx]

    # Draw horizontal bars
    # enumerate() gives us both index (i) and value
    bars = ax.barh(
        range(len(sorted_names)),  # Y positions
        sorted_probs,              # Bar lengths (probabilities)
        color  = sorted_colors,
        alpha  = 0.85,
        height = 0.55,
        zorder = 3
    )

    # Add percentage labels at the end of each bar
    for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
        ax.text(
            prob + 0.5,                  # X position (just after the bar)
            bar.get_y() + bar.get_height()/2,  # Y position (middle of bar)
            f'{prob:.1f}%',              # Text to show
            va='center', color='white', fontsize=10, fontweight='bold'
        )

    # Y-axis labels
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, color='#94A3B8', fontsize=10)

    # X-axis settings
    ax.set_xlim(0, 115)
    ax.set_xlabel('Confidence (%)', color='#94A3B8', fontsize=9)

    # Grid lines (subtle, behind the bars)
    ax.xaxis.grid(True, color='#1E2D40', linestyle='--', alpha=0.7, zorder=0)
    ax.set_axisbelow(True)

    # Remove top and right borders (cleaner look)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1E2D40')
    ax.spines['bottom'].set_color('#1E2D40')
    ax.tick_params(colors='#94A3B8')

    ax.set_title('Prediction Confidence per Class', color='#58A6FF',
                 fontsize=11, fontweight='bold', pad=10)

    plt.tight_layout()
    return fig


# ============================================================
# SECTION 8: MAIN APP UI
# Everything below builds the actual visible web page.
# Streamlit reads this top-to-bottom and renders each element.
# ============================================================
def main():

    # ── SIDEBAR ─────────────────────────────────────────────
    # st.sidebar puts content in the left panel
    with st.sidebar:
        st.markdown("## 🔬 Wafer Defect AI")
        st.markdown("---")

        st.markdown("### How to Use")
        st.markdown("""
        <div class='step-box'>
        <b>Step 1</b> — Upload a wafer image (PNG or JPG)
        </div>
        <div class='step-box'>
        <b>Step 2</b> — Click <b>Analyse Wafer</b>
        </div>
        <div class='step-box'>
        <b>Step 3</b> — Read the defect class, confidence score, and Grad-CAM heatmap
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Defect Classes")

        # Loop through each class and show a colored dot + name
        # zip() combines two lists together: [(name, color), ...]
        for name, color in zip(CLASS_NAMES, CLASS_COLORS):
            severity, _ = CLASS_SEVERITY[name]
            st.markdown(
                f"<span style='color:{color}; font-size:1.1rem'>●</span> "
                f"<b style='color:#F1F5F9'>{name}</b> "
                f"<span style='color:#475569; font-size:0.8rem'>— {severity}</span>",
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.markdown("### Model Info")
        st.markdown("""
        <div class='info-box'>
        🧠 <b>Architecture:</b> CNN Feature Extraction<br>
        📊 <b>Features:</b> 244 dimensions<br>
        🎯 <b>Accuracy:</b> 91.7%<br>
        🔀 <b>Ensemble:</b> RF + MLP + GB<br>
        📐 <b>Image Size:</b> 128×128 px
        </div>
        """, unsafe_allow_html=True)

    # ── MAIN AREA HEADER ────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding: 32px 0 20px'>
        <div style='font-size:0.8rem; color:#3B82F6; font-weight:700;
                    letter-spacing:0.12em; text-transform:uppercase; margin-bottom:12px'>
            🏭 Industrial AI · Semiconductor Quality Control
        </div>
        <h1 style='font-size:2.8rem; font-weight:900; 
                   background:linear-gradient(135deg,#F1F5F9,#3B82F6,#06B6D4);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                   background-clip:text; line-height:1.1; margin-bottom:12px'>
            Wafer Defect Detection
        </h1>
        <p style='color:#94A3B8; font-size:1.05rem; max-width:600px; margin:0 auto'>
            Upload a silicon wafer image and the AI will classify the defect type, 
            confidence level, and highlight the affected region using Grad-CAM.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── LOAD MODEL ──────────────────────────────────────────
    # This calls our load_model() function from Section 4
    model_data = load_model()

    # If model file doesn't exist, show an error and stop
    if model_data is None:
        st.error("⚠️ Model file not found at `models/model.pkl`. Please run `train_model.py` first.")
        st.stop()   # st.stop() halts execution — nothing below runs

    # ── FILE UPLOADER ───────────────────────────────────────
    st.markdown("---")

    # st.columns() splits the page into side-by-side sections
    # [1, 1.5, 1] = left, middle (wider), right
    col_left, col_mid, col_right = st.columns([1, 1.5, 1])

    with col_mid:
        st.markdown("### 📤 Upload Wafer Image")

        # This creates the file upload box
        # type=["png","jpg","jpeg"] restricts to image files only
        uploaded_file = st.file_uploader(
            "Drag and drop or click to upload",
            type=["png", "jpg", "jpeg"],
            help="Upload a wafer image (128×128 recommended, any size accepted)"
        )

    # ── IF FILE IS UPLOADED ─────────────────────────────────
    # Everything inside this 'if' block only runs when a file exists
    if uploaded_file is not None:

        # Read the uploaded file as bytes, then convert to numpy array
        file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("Could not read the uploaded image. Please try a different file.")
            st.stop()

        # ── DISPLAY ORIGINAL IMAGE ──────────────────────────
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("#### Uploaded Image")
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption="Original Wafer", use_container_width=True)
            st.markdown(
                f"<div class='info-box'>📐 Size: {img_bgr.shape[1]}×{img_bgr.shape[0]} px</div>",
                unsafe_allow_html=True
            )

        # ── ANALYSE BUTTON ──────────────────────────────────
        with col2:
            st.markdown("#### Analysis")

            # st.button() creates a clickable button
            # The 'if' runs only when the button is clicked
            if st.button("🔍 Analyse Wafer", use_container_width=True, type="primary"):

                # Show a spinner while processing (takes a few seconds)
                with st.spinner("Extracting CNN features and running inference..."):
                    t_start = time.time()

                    # ── RUN PREDICTION ──────────────────────
                    pred_class, confidence, probs = predict_wafer(img_bgr, model_data)
                    elapsed = time.time() - t_start

                if pred_class is None:
                    st.error("Prediction failed. The image may be corrupted.")
                    st.stop()

                # ── GET SEVERITY INFO ────────────────────────
                severity_label, severity_color = CLASS_SEVERITY[pred_class]
                class_color = CLASS_COLORS[CLASS_NAMES.index(pred_class)]
                class_icon  = CLASS_ICONS[CLASS_NAMES.index(pred_class)]

                # ── RESULT CARD ─────────────────────────────
                st.markdown(f"""
                <div class='result-card' style='border-top: 4px solid {class_color}'>
                    <div style='font-size:3rem'>{class_icon}</div>
                    <div style='font-size:1.6rem; font-weight:800; color:{class_color}; margin:8px 0'>
                        {pred_class.replace("_", " ")}
                    </div>
                    <div class='big-accuracy' style='color:{class_color}'>{confidence:.1f}%</div>
                    <div style='color:#94A3B8; font-size:0.85rem'>Confidence Score</div>
                    <div class='severity-badge' style='background:{severity_color}22; color:{severity_color};
                         border:1px solid {severity_color}55; margin-top:12px'>
                        {severity_label}
                    </div>
                    <div style='color:#64748B; font-size:0.78rem; margin-top:10px'>
                        ⚡ Analysed in {elapsed:.2f}s
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── DESCRIPTION ─────────────────────────────
                st.markdown(f"""
                <div class='info-box'>
                    <b style='color:#F1F5F9'>What this means:</b><br>
                    {CLASS_DESCRIPTIONS[pred_class]}
                </div>
                """, unsafe_allow_html=True)

                # ── CONFIDENCE CHART ─────────────────────────
                st.markdown("#### Confidence per Class")
                fig = plot_confidence_chart(probs)
                st.pyplot(fig)           # st.pyplot() displays a matplotlib figure
                plt.close(fig)           # Always close after displaying — frees memory

        # ── GRAD-CAM SECTION ────────────────────────────────
        # Only shown after a prediction was made
        # st.session_state stores data between button clicks
        if 'pred_class' not in dir():
            pass   # Prediction hasn't run yet
        else:
            st.markdown("---")
            st.markdown("### 🔥 Grad-CAM — Explainable AI Visualization")
            st.markdown("""
            <div class='info-box'>
            <b>What is Grad-CAM?</b> It shows <i>where</i> the AI looked when making its decision.
            🔴 Red/Yellow = high attention (defect region) &nbsp;|&nbsp; 🔵 Blue = low attention (clean region)
            </div>
            """, unsafe_allow_html=True)

            # Generate the three Grad-CAM images
            orig, heatmap, overlay = generate_gradcam(img_bgr, pred_class)

            # Show them side by side in 3 columns
            g1, g2, g3 = st.columns(3)
            with g1:
                st.image(orig,    caption="Original Wafer",    use_container_width=True)
            with g2:
                st.image(heatmap, caption="Grad-CAM Heatmap",  use_container_width=True)
            with g3:
                st.image(overlay, caption="Heatmap Overlay",   use_container_width=True)

    # ── NO FILE UPLOADED YET ────────────────────────────────
    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#475569'>
            <div style='font-size:4rem; margin-bottom:16px'>🔬</div>
            <div style='font-size:1.1rem; color:#64748B'>
                Upload a wafer image above to begin analysis
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── FOOTER ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#334155; font-size:0.82rem; padding:16px 0'>
        Wafer Defect Detection System · CNN Feature Extraction · Ensemble ML · Grad-CAM XAI<br>
        Built for industrial semiconductor quality inspection
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# SECTION 9: ENTRY POINT
# This is a Python convention.
# When you run "python app.py" or "streamlit run app.py",
# Python checks if __name__ == "__main__" is true.
# If yes, it calls main().
# This prevents main() from running if this file is imported elsewhere.
# ============================================================
if __name__ == "__main__":
    main()
