"""
Wafer Defect Detection System - Synthetic Dataset Generator
Generates realistic wafer images with various defect patterns
"""

import numpy as np
import cv2
import os
from PIL import Image, ImageFilter, ImageDraw
import random
import json

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
IMG_SIZE = 128
NUM_IMAGES_PER_CLASS = 300
OUTPUT_DIR = "data"

DEFECT_CLASSES = {
    "Normal": 0,
    "Scratch": 1,
    "Crack": 2,
    "Contamination": 3,
    "Edge_Defect": 4,
}

random.seed(42)
np.random.seed(42)


# ─────────────────────────────────────────────────────────────
# BASE WAFER GENERATOR
# ─────────────────────────────────────────────────────────────
def create_base_wafer(size=IMG_SIZE):
    """Creates a realistic circular silicon wafer base image."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    radius = int(size * 0.46)

    # Silicon base color - grey/metallic
    cv2.circle(img, (cx, cy), radius, (160, 155, 150), -1)

    # Add metallic texture (grain noise)
    noise = np.random.normal(0, 12, (size, size, 3)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add subtle circular diffraction rings (real wafers have these)
    for r in range(20, radius, 18):
        alpha = random.uniform(0.1, 0.25)
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), r, (180, 175, 170), 1)
        img = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

    # Add slight vignette at edges
    mask = np.zeros((size, size), dtype=np.float32)
    cv2.circle(mask, (cx, cy), radius, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    for c in range(3):
        img[:, :, c] = (img[:, :, c] * mask).astype(np.uint8)

    # Flat zone indicator (notch at bottom)
    notch_angle = np.radians(270)
    nx = int(cx + (radius - 5) * np.cos(notch_angle))
    ny = int(cy + (radius - 5) * np.sin(notch_angle))
    cv2.circle(img, (nx, ny), 4, (80, 78, 75), -1)

    return img


# ─────────────────────────────────────────────────────────────
# DEFECT GENERATORS
# ─────────────────────────────────────────────────────────────
def add_scratch(img):
    """Linear scratch defect - common from handling."""
    result = img.copy()
    size = img.shape[0]
    cx, cy = size // 2, size // 2
    radius = int(size * 0.44)

    for _ in range(random.randint(1, 3)):
        angle = random.uniform(0, np.pi)
        length = random.randint(int(size * 0.2), int(size * 0.65))
        thickness = random.randint(1, 3)
        x1 = int(cx + np.cos(angle) * length * 0.5)
        y1 = int(cy + np.sin(angle) * length * 0.5)
        x2 = int(cx - np.cos(angle) * length * 0.5)
        y2 = int(cy - np.sin(angle) * length * 0.5)

        color = (random.randint(200, 240), random.randint(195, 235), random.randint(190, 230))
        cv2.line(result, (x1, y1), (x2, y2), color, thickness)

        # Add slight blur to scratch edges
        scratch_mask = np.zeros_like(result)
        cv2.line(scratch_mask, (x1, y1), (x2, y2), (1, 1, 1), thickness + 2)
        result = cv2.GaussianBlur(result, (3, 3), 0) * scratch_mask + result * (1 - scratch_mask)
        result = result.astype(np.uint8)

    return result


def add_crack(img):
    """Branching crack defect - structural failure pattern."""
    result = img.copy()
    size = img.shape[0]
    cx, cy = size // 2, size // 2

    def draw_crack_branch(start, angle, length, depth=0):
        if depth > 3 or length < 5:
            return
        end_x = int(start[0] + np.cos(angle) * length)
        end_y = int(start[1] + np.sin(angle) * length)
        end_x = max(0, min(size - 1, end_x))
        end_y = max(0, min(size - 1, end_y))
        color = (random.randint(50, 90), random.randint(48, 88), random.randint(45, 85))
        cv2.line(result, start, (end_x, end_y), color, 1)

        # Branch
        if random.random() > 0.4:
            branch_angle = angle + random.uniform(-0.6, 0.6)
            draw_crack_branch((end_x, end_y), branch_angle, length * random.uniform(0.4, 0.7), depth + 1)
        if random.random() > 0.6:
            branch_angle2 = angle + random.uniform(-1.2, 1.2)
            draw_crack_branch((end_x, end_y), branch_angle2, length * random.uniform(0.3, 0.5), depth + 1)

    start_x = cx + random.randint(-20, 20)
    start_y = cy + random.randint(-20, 20)
    angle = random.uniform(0, 2 * np.pi)
    draw_crack_branch((start_x, start_y), angle, random.randint(25, 45), 0)

    return result


def add_contamination(img):
    """Particle/chemical contamination spots."""
    result = img.copy()
    size = img.shape[0]
    cx, cy = size // 2, size // 2
    radius = int(size * 0.44)

    num_spots = random.randint(3, 12)
    for _ in range(num_spots):
        angle = random.uniform(0, 2 * np.pi)
        r = random.uniform(0, radius * 0.85)
        x = int(cx + r * np.cos(angle))
        y = int(cy + r * np.sin(angle))
        spot_r = random.randint(2, 10)
        
        # Contamination types: dark particles or bright chemical spots
        if random.random() > 0.5:
            color = (random.randint(20, 60), random.randint(18, 55), random.randint(15, 50))
        else:
            color = (random.randint(220, 255), random.randint(215, 250), random.randint(200, 240))
        
        cv2.circle(result, (x, y), spot_r, color, -1)
        # Blur to make it look like a real deposit
        roi = result[max(0, y-spot_r-2):y+spot_r+2, max(0, x-spot_r-2):x+spot_r+2]
        if roi.size > 0:
            blurred_roi = cv2.GaussianBlur(roi, (5, 5), 0)
            result[max(0, y-spot_r-2):y+spot_r+2, max(0, x-spot_r-2):x+spot_r+2] = blurred_roi

    return result


def add_edge_defect(img):
    """Edge chipping/breakage defect."""
    result = img.copy()
    size = img.shape[0]
    cx, cy = size // 2, size // 2
    radius = int(size * 0.44)

    num_defects = random.randint(1, 4)
    for _ in range(num_defects):
        angle = random.uniform(0, 2 * np.pi)
        defect_size = random.randint(5, 18)
        
        ex = int(cx + (radius - 4) * np.cos(angle))
        ey = int(cy + (radius - 4) * np.sin(angle))
        
        pts = []
        for i in range(6):
            a = angle + random.uniform(-0.4, 0.4) + i * (np.pi / 3)
            r_offset = random.uniform(0.5, 1.0) * defect_size
            pts.append([
                int(ex + r_offset * np.cos(a)),
                int(ey + r_offset * np.sin(a))
            ])
        
        pts = np.array(pts, dtype=np.int32)
        # Black = missing material
        cv2.fillPoly(result, [pts], (0, 0, 0))
        # Add bright fracture edge
        cv2.polylines(result, [pts], True, (200, 195, 190), 1)

    return result


# ─────────────────────────────────────────────────────────────
# AUGMENTATION
# ─────────────────────────────────────────────────────────────
def augment_image(img):
    """Apply random augmentations for data diversity."""
    # Random rotation
    angle = random.uniform(0, 360)
    size = img.shape[0]
    M = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (size, size))

    # Random brightness
    factor = random.uniform(0.75, 1.25)
    img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    # Random gaussian noise
    if random.random() > 0.5:
        noise = np.random.normal(0, random.uniform(3, 10), img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Random horizontal/vertical flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    return img


# ─────────────────────────────────────────────────────────────
# MAIN GENERATION
# ─────────────────────────────────────────────────────────────
DEFECT_FUNCS = {
    "Normal": lambda img: img,
    "Scratch": add_scratch,
    "Crack": add_crack,
    "Contamination": add_contamination,
    "Edge_Defect": add_edge_defect,
}

def generate_dataset():
    print("=" * 60)
    print("  WAFER DEFECT DETECTION - DATASET GENERATION")
    print("=" * 60)

    total_generated = 0
    stats = {}

    for class_name, class_idx in DEFECT_CLASSES.items():
        class_dir = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(class_dir, exist_ok=True)
        defect_func = DEFECT_FUNCS[class_name]
        count = 0

        print(f"\n  [{class_idx+1}/5] Generating {class_name} images...", end="")

        for i in range(NUM_IMAGES_PER_CLASS):
            base = create_base_wafer(IMG_SIZE)
            wafer = defect_func(base)
            wafer = augment_image(wafer)

            filename = f"{class_name}_{i:04d}.png"
            filepath = os.path.join(class_dir, filename)
            cv2.imwrite(filepath, wafer)
            count += 1

            if (i + 1) % 100 == 0:
                print(f" {i+1}", end="", flush=True)

        stats[class_name] = count
        total_generated += count
        print(f"  ✓ {count} images")

    print(f"\n{'='*60}")
    print(f"  TOTAL GENERATED: {total_generated} images")
    print(f"  IMAGE SIZE: {IMG_SIZE}x{IMG_SIZE} pixels")
    print(f"  CLASSES: {len(DEFECT_CLASSES)}")
    print(f"  OUTPUT: {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    # Save stats
    with open(os.path.join(OUTPUT_DIR, "dataset_info.json"), "w") as f:
        json.dump({
            "total_images": total_generated,
            "image_size": IMG_SIZE,
            "classes": stats,
            "class_indices": DEFECT_CLASSES
        }, f, indent=2)

    return stats


if __name__ == "__main__":
    generate_dataset()
