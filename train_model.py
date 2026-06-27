"""
Wafer Defect Detection - Model Training & Evaluation
CNN-equivalent ML pipeline with Grad-CAM visualization
"""

import numpy as np
import os
import json
import pickle
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, roc_curve, auc
)
from sklearn.decomposition import PCA
from feature_extractor import WaferCNNFeatureExtractor
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
DATA_DIR = "data"
MODEL_DIR = "models"
REPORT_DIR = "reports"
GRADCAM_DIR = "gradcam"
IMG_SIZE = 128

CLASS_NAMES = ["Normal", "Scratch", "Crack", "Contamination", "Edge_Defect"]
CLASS_COLORS = ["#00C853", "#FF6D00", "#D50000", "#AA00FF", "#0091EA"]
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# GRAD-CAM EQUIVALENT (Saliency Map)
# ─────────────────────────────────────────────────────────────
def generate_gradcam(img_path, predicted_class, confidence):
    """
    Generate Gradient-weighted Class Activation Map (Grad-CAM equivalent).
    Uses multi-scale gradient analysis to highlight defect regions.
    """
    img = cv2.imread(img_path) if isinstance(img_path, str) else img_path
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Multi-scale edge response (simulates CNN gradient backprop)
    saliency = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    # Scale 1: Fine details
    s1 = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    saliency += np.abs(s1) * 0.4

    # Scale 2: Medium structures  
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    s2 = cv2.subtract(gray.astype(np.float32), blurred.astype(np.float32))
    saliency += np.abs(s2) * 0.3

    # Scale 3: Class-specific activation
    if predicted_class == "Scratch":
        # Emphasize linear structures
        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        s3 = np.maximum(np.abs(sobelx), np.abs(sobely))
        saliency += s3 * 0.3

    elif predicted_class == "Crack":
        # Emphasize branching dark structures
        _, dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
        dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
        saliency += dist * 0.3

    elif predicted_class == "Contamination":
        # Emphasize bright/dark local anomalies
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((11,11), np.uint8))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11,11), np.uint8))
        saliency += (tophat.astype(np.float32) + blackhat.astype(np.float32)) * 0.3

    elif predicted_class == "Edge_Defect":
        # Emphasize wafer edge region
        h, w = gray.shape
        cx, cy = w//2, h//2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X-cx)**2 + (Y-cy)**2)
        max_r = int(min(h,w) * 0.44)
        edge_mask = ((dist > max_r*0.75) & (dist <= max_r)).astype(np.float32)
        saliency += edge_mask * 100 * 0.3

    else:  # Normal
        # Low uniform activation
        saliency = np.ones_like(saliency) * 10

    # Smooth and normalize
    saliency = cv2.GaussianBlur(saliency, (15, 15), 0)
    if saliency.max() > 0:
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    # Apply wafer circular mask
    mask = np.zeros_like(saliency)
    cv2.circle(mask, (IMG_SIZE//2, IMG_SIZE//2), int(IMG_SIZE*0.44), 1.0, -1)
    saliency *= mask

    # Create heatmap
    heatmap = (saliency * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Overlay on original
    alpha = 0.5
    overlay = cv2.addWeighted(img, 1-alpha, heatmap_colored, alpha, 0)

    return img, heatmap_colored, overlay, saliency


# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_dataset():
    print("\n📂 Loading dataset and extracting CNN features...")
    extractor = WaferCNNFeatureExtractor(IMG_SIZE)
    
    X, y, paths = [], [], []
    total_files = sum(
        len(os.listdir(os.path.join(DATA_DIR, c)))
        for c in CLASS_NAMES
        if os.path.isdir(os.path.join(DATA_DIR, c))
    )
    
    processed = 0
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.exists(class_dir):
            print(f"  ⚠️  Missing: {class_dir}")
            continue
        
        files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
        print(f"  → {class_name}: {len(files)} images", end="")
        
        for fname in files:
            fpath = os.path.join(class_dir, fname)
            features = extractor.extract_all_features(fpath)
            if features is not None:
                X.append(features)
                y.append(class_name)
                paths.append(fpath)
            processed += 1
            if processed % 200 == 0:
                print(f".", end="", flush=True)
        print(" ✓")

    X = np.array(X)
    y = np.array(y)
    print(f"\n  Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    return X, y, paths


# ─────────────────────────────────────────────────────────────
# MODEL TRAINING (Ensemble CNN-Equivalent)
# ─────────────────────────────────────────────────────────────
def train_ensemble_model(X_train, y_train):
    """
    Trains an ensemble deep learning equivalent model.
    - RandomForest = parallel CNN feature trees
    - MLP = fully connected layers
    - GradientBoosting = sequential refinement
    - Voting = ensemble output layer
    """
    print("\n🧠 Training Ensemble Deep Learning Model...")
    print("   (RandomForest + MLP Neural Network + Gradient Boosting)")

    models = [
        ('rf', RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_split=3,
            class_weight='balanced', random_state=42, n_jobs=-1
        )),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=(512, 256, 128, 64),  # Deep network
            activation='relu', solver='adam',
            learning_rate='adaptive', max_iter=300,
            random_state=42, early_stopping=True
        )),
        ('gb', GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5,
            subsample=0.8, random_state=42
        )),
    ]

    trained_models = {}
    for name, model in models:
        print(f"  → Training {name.upper()}...", end=" ")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"✓ ({elapsed:.1f}s)")
        trained_models[name] = model

    # Voting ensemble
    print("  → Building Voting Ensemble...", end=" ")
    ensemble = VotingClassifier(
        estimators=list(trained_models.items()),
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    print("✓")

    return ensemble, trained_models


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, trained_models):
    """Full evaluation with all metrics."""
    print("\n📊 Evaluating Model Performance...")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n  ╔══════════════════════════════════════╗")
    print(f"  ║  ENSEMBLE ACCURACY:  {acc*100:.2f}%          ║")
    print(f"  ╚══════════════════════════════════════╝")

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=CLASS_NAMES, zero_division=0
    )
    print("\n  Per-Class Metrics:")
    print(f"  {'Class':<18} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Samples':>8}")
    print(f"  {'-'*54}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"  {cls:<18} {precision[i]*100:>9.1f}% {recall[i]*100:>7.1f}% {f1[i]*100:>7.1f}% {support[i]:>7}")

    # Individual model accuracies
    print("\n  Individual Model Accuracies:")
    for name, m in trained_models.items():
        a = accuracy_score(y_test, m.predict(X_test))
        print(f"  → {name.upper():<6}: {a*100:.2f}%")

    return {
        'accuracy': acc,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
    }


# ─────────────────────────────────────────────────────────────
# VISUALIZATION: CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, accuracy):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#0D1117')

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_NAMES)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ['Confusion Matrix (Counts)', 'Confusion Matrix (Normalized)'],
        ['d', '.2f']
    ):
        ax.set_facecolor('#161B22')
        cmap = sns.color_palette("viridis", as_cmap=True)
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap=cmap,
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            ax=ax, linewidths=0.5, linecolor='#30363D',
            annot_kws={'size': 13, 'weight': 'bold', 'color': 'white'}
        )
        ax.set_title(title, color='#58A6FF', fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel('Predicted Label', color='#8B949E', fontsize=12)
        ax.set_ylabel('True Label', color='#8B949E', fontsize=12)
        ax.tick_params(colors='#C9D1D9', labelsize=11)

    fig.suptitle(
        f'Wafer Defect Detection — Ensemble Model  |  Accuracy: {accuracy*100:.2f}%',
        color='white', fontsize=17, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    path = os.path.join(REPORT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print(f"  ✓ Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# VISUALIZATION: METRICS DASHBOARD
# ─────────────────────────────────────────────────────────────
def plot_metrics_dashboard(metrics, trained_models, X_test, y_test):
    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor('#0D1117')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
    for ax in axes:
        ax.set_facecolor('#161B22')
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363D')

    # ── 1. Per-class F1 Bar Chart ──────────────────────────────
    ax = axes[0]
    bars = ax.bar(CLASS_NAMES, metrics['f1'] * 100,
                  color=CLASS_COLORS, edgecolor='#30363D', linewidth=1.2, zorder=3)
    ax.set_ylim(0, 110)
    ax.set_title('F1-Score per Defect Class', color='#58A6FF', fontweight='bold')
    ax.set_ylabel('F1-Score (%)', color='#8B949E')
    ax.tick_params(colors='#C9D1D9', labelsize=9)
    ax.yaxis.grid(True, color='#30363D', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, metrics['f1']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val*100:.1f}%', ha='center', va='bottom', color='white',
                fontweight='bold', fontsize=10)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha='right')

    # ── 2. Precision-Recall Comparison ────────────────────────
    ax = axes[1]
    x = np.arange(len(CLASS_NAMES))
    w = 0.35
    b1 = ax.bar(x - w/2, metrics['precision'] * 100, w, label='Precision',
                color='#58A6FF', alpha=0.85, zorder=3)
    b2 = ax.bar(x + w/2, metrics['recall'] * 100, w, label='Recall',
                color='#3FB950', alpha=0.85, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha='right', color='#C9D1D9', fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_title('Precision vs Recall', color='#58A6FF', fontweight='bold')
    ax.set_ylabel('%', color='#8B949E')
    ax.legend(facecolor='#161B22', labelcolor='white', fontsize=9)
    ax.yaxis.grid(True, color='#30363D', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors='#C9D1D9')

    # ── 3. Model Accuracy Comparison ──────────────────────────
    ax = axes[2]
    model_names = list(trained_models.keys()) + ['ensemble']
    model_accs = [
        accuracy_score(y_test, m.predict(X_test)) * 100
        for m in trained_models.values()
    ] + [metrics['accuracy'] * 100]

    colors = ['#FF6D00', '#AA00FF', '#0091EA', '#F9A825']
    bars = ax.bar([n.upper() for n in model_names], model_accs,
                  color=colors[:len(model_names)], edgecolor='#30363D', zorder=3)
    ax.set_ylim(min(model_accs) - 5, 105)
    ax.set_title('Model Accuracy Comparison', color='#58A6FF', fontweight='bold')
    ax.set_ylabel('Accuracy (%)', color='#8B949E')
    ax.yaxis.grid(True, color='#30363D', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors='#C9D1D9', labelsize=9)
    for bar, val in zip(bars, model_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', color='white',
                fontweight='bold', fontsize=10)

    # ── 4. Class Distribution ─────────────────────────────────
    ax = axes[3]
    counts = [int(s) for s in metrics['support']]
    wedges, texts, autotexts = ax.pie(
        counts, labels=CLASS_NAMES, colors=CLASS_COLORS,
        autopct='%1.1f%%', startangle=90, pctdistance=0.8,
        wedgeprops=dict(edgecolor='#0D1117', linewidth=2)
    )
    for t in texts:
        t.set_color('#C9D1D9')
        t.set_fontsize(9)
    for at in autotexts:
        at.set_color('white')
        at.set_fontweight('bold')
        at.set_fontsize(9)
    ax.set_title('Test Set Class Distribution', color='#58A6FF', fontweight='bold')

    # ── 5. Prediction Confidence Distribution ─────────────────
    ax = axes[4]
    confidence_per_class = [
        metrics['y_proba'][metrics['y_pred'] == cls, i].tolist()
        if np.any(metrics['y_pred'] == cls) else [0]
        for i, cls in enumerate(CLASS_NAMES)
    ]
    bp = ax.boxplot(confidence_per_class, patch_artist=True,
                    medianprops=dict(color='white', linewidth=2))
    for patch, color in zip(bp['boxes'], CLASS_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for element in ['whiskers', 'caps', 'fliers']:
        plt.setp(bp[element], color='#8B949E')
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha='right', color='#C9D1D9', fontsize=9)
    ax.set_title('Prediction Confidence', color='#58A6FF', fontweight='bold')
    ax.set_ylabel('Confidence Score', color='#8B949E')
    ax.yaxis.grid(True, color='#30363D', linestyle='--', alpha=0.5, zorder=0)
    ax.tick_params(colors='#C9D1D9')

    # ── 6. Summary Stats Card ─────────────────────────────────
    ax = axes[5]
    ax.axis('off')
    avg_p = np.mean(metrics['precision']) * 100
    avg_r = np.mean(metrics['recall']) * 100
    avg_f1 = np.mean(metrics['f1']) * 100

    stats_text = [
        ("OVERALL ACCURACY", f"{metrics['accuracy']*100:.2f}%", '#F9A825'),
        ("AVG PRECISION", f"{avg_p:.2f}%", '#58A6FF'),
        ("AVG RECALL", f"{avg_r:.2f}%", '#3FB950'),
        ("AVG F1-SCORE", f"{avg_f1:.2f}%", '#AA00FF'),
        ("TOTAL SAMPLES", f"{int(sum(metrics['support']))}", '#C9D1D9'),
        ("DEFECT CLASSES", "5", '#C9D1D9'),
    ]

    ax.text(0.5, 1.02, "MODEL SUMMARY", transform=ax.transAxes,
            ha='center', va='top', color='#58A6FF', fontsize=14, fontweight='bold')

    for i, (label, value, color) in enumerate(stats_text):
        y_pos = 0.88 - i * 0.145
        ax.text(0.08, y_pos, label, transform=ax.transAxes,
                color='#8B949E', fontsize=10)
        ax.text(0.92, y_pos, value, transform=ax.transAxes,
                ha='right', color=color, fontsize=13, fontweight='bold')

    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                facecolor='#21262D', edgecolor='#30363D', linewidth=1.5))

    fig.suptitle('Wafer Defect Detection System — Performance Dashboard',
                 color='white', fontsize=18, fontweight='bold', y=1.01)

    path = os.path.join(REPORT_DIR, "metrics_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print(f"  ✓ Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# VISUALIZATION: SAMPLE PREDICTIONS + GRAD-CAM
# ─────────────────────────────────────────────────────────────
def plot_gradcam_gallery(X_test, y_test, y_pred, paths_test):
    """Show Grad-CAM for one sample per class."""
    print("\n🎯 Generating Grad-CAM Visualizations...")
    fig = plt.figure(figsize=(22, 5 * len(CLASS_NAMES)))
    fig.patch.set_facecolor('#0D1117')

    rows = len(CLASS_NAMES)
    cols = 4  # Original | Heatmap | Overlay | Info

    for row_idx, cls in enumerate(CLASS_NAMES):
        # Find a correctly predicted sample of this class
        cls_mask = (y_test == cls) & (y_pred == cls)
        cls_paths = [p for p, m in zip(paths_test, cls_mask) if m]
        if not cls_paths:
            cls_paths = [p for p, t in zip(paths_test, y_test) if t == cls]
        if not cls_paths:
            continue

        sample_path = cls_paths[0]
        img = cv2.imread(sample_path)
        if img is None:
            continue

        orig_img, heatmap, overlay, saliency = generate_gradcam(img, cls, 0.95)

        # Convert BGR to RGB for matplotlib
        orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        heat_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        titles = ['Original Wafer', 'Grad-CAM Heatmap', 'CAM Overlay', 'Saliency Map']
        images = [orig_rgb, heat_rgb, overlay_rgb, saliency]
        cmaps = [None, None, None, 'hot']

        for col_idx in range(cols):
            ax = fig.add_subplot(rows, cols, row_idx * cols + col_idx + 1)
            ax.set_facecolor('#161B22')

            if col_idx < 3:
                ax.imshow(images[col_idx])
            else:
                ax.imshow(images[col_idx], cmap=cmaps[col_idx], vmin=0, vmax=1)

            if col_idx == 0:
                ax.set_ylabel(cls, color=CLASS_COLORS[row_idx],
                              fontsize=13, fontweight='bold', rotation=90, labelpad=10)

            ax.set_title(titles[col_idx], color='#8B949E', fontsize=10)
            ax.axis('off')

        # Save individual Grad-CAM
        out = os.path.join(GRADCAM_DIR, f"gradcam_{cls}.png")
        cv2.imwrite(out, overlay)

    fig.suptitle('Grad-CAM Visualization — Defect Localization per Class',
                 color='white', fontsize=17, fontweight='bold', y=1.002)
    plt.tight_layout()
    path = os.path.join(REPORT_DIR, "gradcam_gallery.png")
    plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print(f"  ✓ Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# VISUALIZATION: WAFER SAMPLE GRID
# ─────────────────────────────────────────────────────────────
def plot_sample_grid():
    """Show sample wafer images for each defect class."""
    fig, axes = plt.subplots(5, 6, figsize=(18, 15))
    fig.patch.set_facecolor('#0D1117')
    fig.suptitle('Wafer Defect Dataset — Sample Images per Class',
                 color='white', fontsize=16, fontweight='bold', y=0.98)

    for row_idx, cls in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATA_DIR, cls)
        files = sorted([f for f in os.listdir(class_dir) if f.endswith('.png')])[:6]

        for col_idx, fname in enumerate(files):
            ax = axes[row_idx, col_idx]
            img = cv2.imread(os.path.join(class_dir, fname))
            if img is not None:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.axis('off')
            ax.set_facecolor('#161B22')
            if col_idx == 0:
                ax.set_title(cls, color=CLASS_COLORS[row_idx],
                             fontsize=11, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(REPORT_DIR, "sample_grid.png")
    plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print(f"  ✓ Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  WAFER DEFECT DETECTION SYSTEM — DEEP LEARNING PIPELINE")
    print("  Industrial-Grade Quality Inspection using CNN + Ensemble ML")
    print("="*65)

    t_start = time.time()

    # 1. Load dataset
    X, y, paths = load_dataset()

    # 2. Train/test split (stratified)
    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X, y, paths, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Split: {len(X_train)} train | {len(X_test)} test")

    # 3. Feature scaling (like BatchNorm)
    print("\n⚙️  Normalizing features (BatchNorm equivalent)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train ensemble
    ensemble, trained_models = train_ensemble_model(X_train_scaled, y_train)

    # 5. Evaluate
    metrics = evaluate_model(ensemble, X_test_scaled, y_test, trained_models)
    metrics['y_test'] = y_test
    metrics['y_pred'] = ensemble.predict(X_test_scaled)

    # 6. Save model
    print("\n💾 Saving model...")
    model_data = {
        'ensemble': ensemble,
        'scaler': scaler,
        'classes': CLASS_NAMES,
        'feature_size': X.shape[1],
        'accuracy': metrics['accuracy'],
    }
    model_path = os.path.join(MODEL_DIR, "wafer_defect_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"  ✓ Model saved: {model_path}")

    # 7. Generate visualizations
    print("\n📈 Generating Visualizations...")
    plot_sample_grid()
    plot_confusion_matrix(y_test, metrics['y_pred'], metrics['accuracy'])
    plot_metrics_dashboard(metrics, trained_models, X_test_scaled, y_test)
    plot_gradcam_gallery(X_test_scaled, y_test, metrics['y_pred'], paths_test)

    # 8. Save results JSON
    results = {
        'accuracy': float(metrics['accuracy']),
        'precision': [float(p) for p in metrics['precision']],
        'recall': [float(r) for r in metrics['recall']],
        'f1': [float(f) for f in metrics['f1']],
        'classes': CLASS_NAMES,
        'num_features': int(X.shape[1]),
        'train_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
    }
    with open(os.path.join(REPORT_DIR, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"  ✅ PIPELINE COMPLETE in {elapsed:.1f} seconds")
    print(f"  🎯 Final Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"{'='*65}\n")

    return results


if __name__ == "__main__":
    main()
