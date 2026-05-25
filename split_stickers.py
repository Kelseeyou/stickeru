"""
Split sticker sheets into individual stickers using connected-component detection.
Outputs PNG files with transparent backgrounds into stickers/split/
"""

from PIL import Image, ImageFilter
import numpy as np
from scipy import ndimage
import os, json

STICKER_DIR = "stickers"
OUTPUT_DIR  = os.path.join(STICKER_DIR, "split")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Which sheets to split, and tuning params per sheet
# (filename, dilation_px, min_area_px, padding_px)
SHEETS = [
    ("angel_wings_collage.jpg",  18, 800,  12),
    ("angel_wings_sheet.jpg",    16, 600,  10),
    ("y2k_sanrio.jpg",           14, 800,  10),
    ("text_korean_jp.jpg",       10, 400,  8),
    ("polka_bows_music.jpg",     12, 500,  8),
    ("stars_animalprint.jpg",    14, 1000, 10),
    ("stars_iridescent.jpg",     16, 1200, 10),
    ("decor_pink_alphabet.jpg",  8,  300,  6),
    ("decor_3d_charms.jpg",      16, 800,  10),
]

def detect_background(arr):
    """Sample corners to estimate background color and type."""
    h, w = arr.shape[:2]
    s = 10  # sample size
    corners = [
        arr[:s, :s], arr[:s, -s:],
        arr[-s:, :s], arr[-s:, -s:]
    ]
    samples = np.concatenate([c.reshape(-1, arr.shape[2]) for c in corners])
    bg_color = np.median(samples, axis=0)[:3]
    brightness = np.mean(bg_color)
    return brightness < 80, bg_color   # (is_dark, bg_color)

def make_fg_mask(arr, is_dark, bg_color, threshold=35):
    """Return boolean mask where True = foreground (non-background)."""
    rgb = arr[:, :, :3].astype(float)
    diff = np.abs(rgb - bg_color).max(axis=2)
    if is_dark:
        # also flag any bright pixel regardless of bg match
        brightness = rgb.mean(axis=2)
        return (diff > threshold) | (brightness > 60)
    else:
        return diff > threshold

def split_sheet(filename, dilation, min_area, padding):
    path = os.path.join(STICKER_DIR, filename)
    if not os.path.exists(path):
        print(f"  SKIP (not found): {filename}")
        return []

    img  = Image.open(path).convert("RGBA")
    arr  = np.array(img)
    is_dark, bg_color = detect_background(arr)

    fg = make_fg_mask(arr, is_dark, bg_color).astype(np.uint8)

    # Dilate to merge nearby fragments of the same sticker
    struct = ndimage.generate_binary_structure(2, 1)
    fg_dilated = ndimage.binary_dilation(fg, structure=struct, iterations=dilation)

    # Label connected components
    labeled, num = ndimage.label(fg_dilated)
    print(f"  {filename}: bg={'dark' if is_dark else 'light'}, {num} blobs found")

    h, w = arr.shape[:2]
    base = os.path.splitext(filename)[0]
    saved = []

    for lbl in range(1, num + 1):
        blob = labeled == lbl
        rows = np.where(blob.any(axis=1))[0]
        cols = np.where(blob.any(axis=0))[0]
        if not len(rows) or not len(cols):
            continue
        y1, y2 = rows[0], rows[-1]
        x1, x2 = cols[0], cols[-1]
        area = (y2 - y1 + 1) * (x2 - x1 + 1)
        if area < min_area:
            continue

        # Tight crop from original with padding
        cy1 = max(0, y1 - padding)
        cy2 = min(h, y2 + padding + 1)
        cx1 = max(0, x1 - padding)
        cx2 = min(w, x2 + padding + 1)
        cropped = img.crop((cx1, cy1, cx2, cy2))

        # Make background transparent
        cr_arr = np.array(cropped.convert("RGBA"))
        cr_rgb = cr_arr[:, :, :3].astype(float)
        diff   = np.abs(cr_rgb - bg_color).max(axis=2)
        if is_dark:
            bg_px = (diff <= 35) & (cr_rgb.mean(axis=2) < 60)
        else:
            bg_px = diff <= 35
        cr_arr[bg_px, 3] = 0   # make background transparent

        out_img  = Image.fromarray(cr_arr, "RGBA")
        out_name = f"{base}_{len(saved)+1:02d}.png"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        out_img.save(out_path)
        saved.append(f"stickers/split/{out_name}")

    print(f"    → saved {len(saved)} stickers")
    return saved

# Run
all_results = {}
for entry in SHEETS:
    fname, dil, mina, pad = entry
    print(f"\nProcessing: {fname}")
    results = split_sheet(fname, dil, mina, pad)
    all_results[os.path.splitext(fname)[0]] = results

# Save manifest so JS can read it
manifest_path = os.path.join(STICKER_DIR, "split_manifest.json")
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\nManifest saved to {manifest_path}")
print("Done.")
