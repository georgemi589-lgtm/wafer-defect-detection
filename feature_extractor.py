"""
Wafer Defect Detection - CNN-Style Feature Extraction
Extracts rich visual features using multi-scale analysis
(Equivalent to a 5-layer CNN with pooling and feature maps)
"""

import numpy as np
import cv2
from scipy import stats as scipy_stats
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import sobel, gabor
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# CNN-EQUIVALENT FEATURE EXTRACTION LAYERS
# ─────────────────────────────────────────────────────────────

class WaferCNNFeatureExtractor:
    """
    Multi-layer feature extractor simulating CNN behavior:
    
    Layer 1: Edge detection (like Conv2D with Sobel/Canny kernels)
    Layer 2: Texture analysis (GLCM = equivalent to conv feature maps)
    Layer 3: Frequency domain (FFT = deep CNN frequency features)
    Layer 4: Local Binary Patterns (rotation-invariant texture)
    Layer 5: Gabor filters (orientation-specific feature maps)
    Layer 6: Spatial statistics (global average pooling equivalent)
    Layer 7: Morphological features (shape-based features)
    """

    def __init__(self, img_size=128):
        self.img_size = img_size
        self.feature_names = []

    def preprocess(self, img):
        """Normalize and prepare image."""
        if isinstance(img, str):
            img = cv2.imread(img)
        if img is None:
            return None
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (self.img_size, self.img_size))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img, gray

    # ── LAYER 1: Edge Features (Conv2D equivalent) ──────────────
    def extract_edge_features(self, gray):
        """Detects scratches, cracks via edge maps."""
        features = []

        # Canny edges at multiple thresholds
        for t1, t2 in [(30, 80), (50, 150), (80, 200)]:
            edges = cv2.Canny(gray, t1, t2)
            features.append(np.mean(edges) / 255.0)
            features.append(np.std(edges) / 255.0)

        # Sobel gradients (horizontal + vertical)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude),
            np.percentile(magnitude, 75),
            np.percentile(magnitude, 95),
        ])

        # Laplacian (detects cracks/sharp features)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.extend([
            np.mean(np.abs(laplacian)),
            np.std(laplacian),
            np.var(laplacian),
        ])

        # Edge density in quadrants (spatial distribution)
        edges_main = cv2.Canny(gray, 50, 150)
        h, w = edges_main.shape
        quadrants = [
            edges_main[:h//2, :w//2],
            edges_main[:h//2, w//2:],
            edges_main[h//2:, :w//2],
            edges_main[h//2:, w//2:]
        ]
        for q in quadrants:
            features.append(np.mean(q) / 255.0)

        # Edge directionality (scratch vs crack discrimination)
        angle = np.arctan2(sobely, sobelx)
        features.extend([
            np.mean(np.abs(np.cos(angle))),
            np.mean(np.abs(np.sin(angle))),
            np.std(angle),
        ])

        return np.array(features)

    # ── LAYER 2: Texture Features (GLCM feature maps) ──────────
    def extract_texture_features(self, gray):
        """Gray-Level Co-occurrence Matrix texture analysis."""
        features = []
        gray_norm = (gray // 4).astype(np.uint8)  # Reduce to 64 levels

        for distance in [1, 3, 5]:
            for angle in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
                try:
                    glcm = graycomatrix(
                        gray_norm, distances=[distance],
                        angles=[angle], levels=64,
                        symmetric=True, normed=True
                    )
                    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                        features.append(float(graycoprops(glcm, prop)[0, 0]))
                except:
                    features.extend([0.0] * 5)

        return np.array(features)

    # ── LAYER 3: Frequency Domain (FFT deep features) ──────────
    def extract_frequency_features(self, gray):
        """Fourier transform reveals periodic/random patterns."""
        features = []

        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = np.log(np.abs(fshift) + 1)

        # Overall frequency statistics
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude),
        ])

        # Radial frequency analysis (ring-based)
        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)

        for r_min, r_max in [(0, 10), (10, 25), (25, 45), (45, 64)]:
            mask = (dist >= r_min) & (dist < r_max)
            if mask.any():
                features.append(np.mean(magnitude[mask]))
                features.append(np.std(magnitude[mask]))

        # Directional energy (detects linear scratches)
        for angle_deg in [0, 45, 90, 135]:
            angle_rad = np.radians(angle_deg)
            mask = np.zeros_like(magnitude)
            thickness = 3
            for r in range(1, min(h, w) // 2):
                x = int(cx + r * np.cos(angle_rad))
                y = int(cy + r * np.sin(angle_rad))
                if 0 <= x < w and 0 <= y < h:
                    mask[max(0,y-thickness):y+thickness, max(0,x-thickness):x+thickness] = 1
            if mask.any():
                features.append(np.mean(magnitude[mask > 0]))

        return np.array(features)

    # ── LAYER 4: LBP Features (rotation-invariant texture) ──────
    def extract_lbp_features(self, gray):
        """Local Binary Pattern - captures micro-texture of contamination."""
        features = []

        for radius in [1, 2, 3]:
            n_points = 8 * radius
            try:
                lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
                hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2,
                                       range=(0, n_points + 2), density=True)
                features.extend(hist.tolist())
                features.extend([np.mean(lbp), np.std(lbp)])
            except:
                features.extend([0.0] * (n_points + 4))

        return np.array(features)

    # ── LAYER 5: Gabor Filter Bank (orientation feature maps) ───
    def extract_gabor_features(self, gray):
        """Gabor filters: orientation-selective like V1 cortex neurons."""
        features = []
        gray_f = gray.astype(np.float32) / 255.0

        for frequency in [0.1, 0.2, 0.35]:
            for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
                try:
                    filt_real, _ = gabor(gray_f, frequency=frequency, theta=theta)
                    features.extend([
                        np.mean(filt_real),
                        np.std(filt_real),
                        np.max(np.abs(filt_real)),
                        np.mean(np.abs(filt_real)),
                    ])
                except:
                    features.extend([0.0] * 4)

        return np.array(features)

    # ── LAYER 6: Spatial Statistics (global pooling) ────────────
    def extract_spatial_features(self, gray, img_bgr):
        """Region-based statistics: intensity distribution analysis."""
        features = []

        # Wafer region mask (circle)
        h, w = gray.shape
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w//2, h//2), int(min(h, w) * 0.44), 255, -1)
        wafer_pixels = gray[mask > 0]

        # Intensity statistics
        features.extend([
            np.mean(wafer_pixels),
            np.std(wafer_pixels),
            np.percentile(wafer_pixels, 10),
            np.percentile(wafer_pixels, 25),
            np.percentile(wafer_pixels, 50),
            np.percentile(wafer_pixels, 75),
            np.percentile(wafer_pixels, 90),
        ])

        # Skewness & kurtosis (distribution shape)
        features.append(float(scipy_stats.skew(wafer_pixels.astype(float))))
        features.append(float(scipy_stats.kurtosis(wafer_pixels.astype(float))))

        # Zone-based analysis (center vs edge vs ring)
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - w//2)**2 + (Y - h//2)**2)
        max_r = int(min(h, w) * 0.44)

        zones = [
            dist <= max_r * 0.33,
            (dist > max_r * 0.33) & (dist <= max_r * 0.67),
            (dist > max_r * 0.67) & (dist <= max_r),
        ]
        for zone in zones:
            zone_pixels = gray[zone]
            if len(zone_pixels) > 0:
                features.extend([np.mean(zone_pixels), np.std(zone_pixels)])
            else:
                features.extend([0.0, 0.0])

        # Color channel analysis (BGR)
        for c in range(3):
            ch = img_bgr[:, :, c]
            ch_pixels = ch[mask > 0]
            features.extend([np.mean(ch_pixels), np.std(ch_pixels)])

        return np.array(features)

    # ── LAYER 7: Morphological Features (shape analysis) ────────
    def extract_morphological_features(self, gray):
        """Morphological operations detect structural defects."""
        features = []

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
        kernel3 = np.ones((3, 3), np.uint8)
        kernel5 = np.ones((5, 5), np.uint8)

        # Opening/Closing residuals (detect small anomalies)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel3)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel3)
        tophat = cv2.morphologyEx(binary, cv2.MORPH_TOPHAT, kernel5)
        blackhat = cv2.morphologyEx(binary, cv2.MORPH_BLACKHAT, kernel5)

        for op in [opened, closed, tophat, blackhat]:
            features.extend([np.mean(op)/255.0, np.std(op)/255.0])

        # Connected components (count anomaly blobs)
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                tophat, connectivity=8
            )
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                features.extend([
                    float(num_labels - 1),
                    float(np.mean(areas)) if len(areas) > 0 else 0.0,
                    float(np.max(areas)) if len(areas) > 0 else 0.0,
                    float(np.sum(areas)) if len(areas) > 0 else 0.0,
                ])
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])
        except:
            features.extend([0.0, 0.0, 0.0, 0.0])

        # Hu Moments (shape invariants)
        moments = cv2.moments(binary)
        hu = cv2.HuMoments(moments).flatten()
        for h_val in hu:
            features.append(float(np.sign(h_val) * np.log10(np.abs(h_val) + 1e-10)))

        return np.array(features)

    # ── MASTER EXTRACTOR ────────────────────────────────────────
    def extract_all_features(self, img_input):
        """Extract all feature vectors and concatenate."""
        result = self.preprocess(img_input)
        if result is None:
            return None
        img_bgr, gray = result

        try:
            f1 = self.extract_edge_features(gray)
            f2 = self.extract_texture_features(gray)
            f3 = self.extract_frequency_features(gray)
            f4 = self.extract_lbp_features(gray)
            f5 = self.extract_gabor_features(gray)
            f6 = self.extract_spatial_features(gray, img_bgr)
            f7 = self.extract_morphological_features(gray)

            all_features = np.concatenate([f1, f2, f3, f4, f5, f6, f7])
            
            # Replace NaN/Inf
            all_features = np.nan_to_num(all_features, nan=0.0, posinf=1e6, neginf=-1e6)
            return all_features

        except Exception as e:
            return None

    def get_feature_count(self):
        """Return expected feature vector length."""
        test_img = np.random.randint(100, 180, (self.img_size, self.img_size, 3), dtype=np.uint8)
        features = self.extract_all_features(test_img)
        return len(features) if features is not None else 0


if __name__ == "__main__":
    extractor = WaferCNNFeatureExtractor()
    n = extractor.get_feature_count()
    print(f"Feature vector length: {n}")
    print("Feature extractor initialized successfully!")
