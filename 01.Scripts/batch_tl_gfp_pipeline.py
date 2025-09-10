import argparse
from pathlib import Path
import numpy as np
import cv2
from tifffile import imread, imwrite
from aicsimageio import AICSImage

# --- Helpers ---
def to_uint12_vis(img, low=1, high=99):
    lo = np.percentile(img, low)
    hi = np.percentile(img, high)
    if hi <= lo: hi = lo + 1e-6
    im01 = np.clip((img - lo) / (hi - lo), 0, 1)
    return (im01 * 4095).astype(np.uint16)

def to_uint8_view(img, low=1, high=99):
    lo = np.percentile(img, low)
    hi = np.percentile(img, high)
    if hi <= lo: hi = lo + 1e-6
    im01 = np.clip((img - lo) / (hi - lo), 0, 1)
    return (im01 * 255).astype(np.uint8)

def add_scalebar_gray12(gray_u12, px_um, bar_um, bar_val=0, text_val=4095,
                        thickness_px=None, margin_px=None):
    assert gray_u12.ndim == 2, "add_scalebar_gray12 expects 2D image"
    img = gray_u12.copy()
    H, W = img.shape[:2]
    if thickness_px is None: thickness_px = max(3, H // 250)
    if margin_px    is None: margin_px    = max(12, H // 45)
    bar_px = max(1, int(round(float(bar_um) / float(px_um))))
    x2 = W - margin_px; x1 = max(margin_px, x2 - bar_px)
    y2 = H - margin_px; y1 = max(margin_px, y2 - thickness_px)
    cv2.rectangle(img, (x1, y1), (x2, y2), int(bar_val), -1)
    label = f"{int(bar_um) if float(bar_um).is_integer() else bar_um:g} um"
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = max(0.5, H / 900.0)
    th   = max(1, thickness_px // 2)
    y_text = max(margin_px + 12, y1 - 5)
    cv2.putText(img, label, (x1, y_text), font, fs, int(0),        th+1, cv2.LINE_AA)
    cv2.putText(img, label, (x1, y_text), font, fs, int(text_val), th,   cv2.LINE_AA)
    return img

def add_scale_bar_any(img, bar_um, px_um,
                      bar_color=(255,0,0), text_color=(255,0,0),
                      thickness_px=5):
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()
    H, W = bgr.shape[:2]
    bar_px   = max(1, int(round(float(bar_um) / float(px_um))))
    margin    = max(12, H // 45)
    x2 = W - margin; x1 = max(margin, x2 - bar_px)
    y2 = H - margin; y1 = max(margin, y2 - thickness_px)
    cv2.rectangle(bgr, (x1, y1), (x2, y2), bar_color, -1)
    label = f"{int(bar_um) if float(bar_um).is_integer() else bar_um:g} um"
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = max(0.5, H / 900.0)
    th   = max(1, thickness_px // 2)
    (tw, th_text), _ = cv2.getTextSize(label, font, fs, th)
    tx = x1 + max(0, (bar_px - tw) // 2)
    ty = max(margin + th_text + 2, y1 - 6)
    cv2.putText(bgr, label, (tx, ty), font, fs, text_color, th, cv2.LINE_AA)
    return bgr

# --- Main pipeline ---
def process_file(file_path, output_dir, px_um, bar_um):
    base_name = file_path.stem
    OUTPUT_DIR = output_dir / base_name
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load TL & GFP
    if file_path.suffix.lower() == ".czi":
        ai = AICSImage(file_path)
        TL  = ai.get_image_data("YX", S=0, T=0, C=1, Z=0)
        GFP = ai.get_image_data("YX", S=0, T=0, C=0, Z=0)
    else:
        if "TL" in file_path.stem:
            TL = imread(file_path)
            GFP_file = file_path.with_name(file_path.stem.replace("TL","GFP") + file_path.suffix)
            GFP = imread(GFP_file)
        else:
            GFP = imread(file_path)
            TL_file = file_path.with_name(file_path.stem.replace("GFP","TL") + file_path.suffix)
            TL = imread(TL_file)

    # Raw 12-bit
    TL_raw12  = TL.astype(np.uint16, copy=False)
    GFP_raw12 = GFP.astype(np.uint16, copy=False)
    imwrite(OUTPUT_DIR / "01_TL_raw12.tif",  TL_raw12,  photometric="minisblack")
    imwrite(OUTPUT_DIR / "02_GFP_raw12.tif", GFP_raw12, photometric="minisblack")

    # 12-bit vis
    TL_vis12           = to_uint12_vis(TL)
    GFP_gray_vis12     = to_uint12_vis(GFP)
    GFP_gray_inv_vis12 = (4095 - GFP_gray_vis12).astype(np.uint16)

    TL_vis12_sb           = add_scalebar_gray12(TL_vis12,           px_um=px_um, bar_um=bar_um)
    GFP_gray_vis12_sb     = add_scalebar_gray12(GFP_gray_vis12,     px_um=px_um, bar_um=bar_um)
    GFP_gray_inv_vis12_sb = add_scalebar_gray12(GFP_gray_inv_vis12, px_um=px_um, bar_um=bar_um)

    imwrite(OUTPUT_DIR / f"03_TL_vis12_sb{bar_um}um.tif",           TL_vis12_sb,           photometric="minisblack")
    imwrite(OUTPUT_DIR / f"04_GFP_gray_vis12_sb{bar_um}um.tif",     GFP_gray_vis12_sb,     photometric="minisblack")
    imwrite(OUTPUT_DIR / f"05_GFP_gray_inv_vis12_sb{bar_um}um.tif", GFP_gray_inv_vis12_sb, photometric="minisblack")

    # 8-bit QC
    TL_view8   = to_uint8_view(TL)
    GFP_view8  = to_uint8_view(GFP)
    GFP_inv8   = 255 - GFP_view8

    TL_view8_sb  = add_scale_bar_any(TL_view8,  bar_um=bar_um, px_um=px_um)
    GFP_view8_sb = add_scale_bar_any(GFP_view8, bar_um=bar_um, px_um=px_um)
    GFP_inv8_sb  = add_scale_bar_any(GFP_inv8,  bar_um=bar_um, px_um=px_um)

    # --- GFP in green (RGB 8-bit) + red scalebar ---
    GFP_green_view8 = np.zeros((*GFP_view8.shape, 3), dtype=np.uint8)
    GFP_green_view8[..., 1] = GFP_view8  # put GFP into green channel
    GFP_green_view8_sb = add_scale_bar_any(GFP_green_view8, bar_um=bar_um, px_um=px_um,
                                       bar_color=(255,0,0), text_color=(255,0,0))

    imwrite(OUTPUT_DIR / f"06_TL_view8bit_sb{bar_um}um.tif",  TL_view8_sb)
    imwrite(OUTPUT_DIR / f"07_GFP_view8bit_sb{bar_um}um.tif", GFP_view8_sb)
    imwrite(OUTPUT_DIR / f"08_GFP_inv8bit_sb{bar_um}um.tif",  GFP_inv8_sb)
    imwrite(OUTPUT_DIR / f"09_GFP_green_view8bit_sb{bar_um}um.tif", GFP_green_view8_sb)

    print(f"Processed {file_path.name} -> {OUTPUT_DIR}")

# --- CLI ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch TL+GFP pipeline")
    parser.add_argument("INPUT_DIR", type=str, help="Input folder with CZI or TIF images")
    parser.add_argument("OUTPUT_DIR", type=str, help="Output folder")
    parser.add_argument("PIXEL_SIZE_UM", type=float, help="Pixel size in micrometers")
    parser.add_argument("BAR_UM", type=float, help="Scalebar length in micrometers")
    args = parser.parse_args()

    input_dir = Path(args.INPUT_DIR)
    output_dir = Path(args.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(list(input_dir.glob("*.czi")) + 
                   list(input_dir.glob("*TL*.tif")) + list(input_dir.glob("*TL*.tiff")) +
                   list(input_dir.glob("*GFP*.tif")) + list(input_dir.glob("*GFP*.tiff")))

    assert files, f"No CZI or TIF images found in {input_dir}"

    for f in files:
        process_file(f, output_dir, args.PIXEL_SIZE_UM, args.BAR_UM)
