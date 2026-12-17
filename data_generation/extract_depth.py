"""
Monocular Depth Extraction for GeoLaV Stage I Novel-View Synthesis (ECCV 2026, Sec. 3.2).

Extracts dense monocular depth maps (`.npy`) from single RGB images using a feed-forward
3D geometry or monocular depth model (Pi3, VGGT, or Depth-Anything-V2).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


def collect_image_paths(img_dir: str, refcoco_dir: str = None, selected_images_file: str = None):
    valid_stems = None
    if selected_images_file:
        with open(selected_images_file, "r", encoding="utf-8") as f:
            valid_stems = {line.strip() for line in f if line.strip()}
    elif refcoco_dir:
        valid_stems = set()
        for split_name in ("refcoco", "refcoco+", "refcocog"):
            ann_path = os.path.join(refcoco_dir, split_name, f"instances_{split_name}_train.json")
            if os.path.isfile(ann_path):
                with open(ann_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for img_info in data.get("images", []):
                    valid_stems.add(os.path.splitext(img_info["file_name"])[0])
        print(f"[ExtractDepth] Collected {len(valid_stems)} unique RefCOCO/+/g image stems.")

    paths = []
    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fname)[0]
        if valid_stems is not None and stem not in valid_stems:
            continue
        paths.append(os.path.join(img_dir, fname))
    return paths


@torch.no_grad()
def run_pi3(image_paths, out_dir, model_path, device):
    tp_pi3 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "Pi3")
    if os.path.isdir(tp_pi3) and tp_pi3 not in sys.path:
        sys.path.insert(0, tp_pi3)
    from pi3.models.pi3 import Pi3

    model = Pi3.from_pretrained(model_path or "yyfz233/Pi3").to(device).eval()
    to_tensor = transforms.ToTensor()
    for img_path in tqdm(image_paths, desc="Extracting depth (Pi3)"):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(out_dir, f"{stem}.npy")
        if os.path.isfile(out_path):
            continue

        img_pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img_pil.size
        # Resize to multiples of 14
        target_w = max(14, round(518 / 14) * 14)
        target_h = max(14, round((orig_h * target_w / orig_w) / 14) * 14)
        img_resized = img_pil.resize((target_w, target_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(img_resized).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 3, H, W]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(tensor)
        depth = out["local_points"][0, 0, :, :, 2].float()  # positive Z depth
        depth = F.interpolate(depth[None, None], size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0]
        np.save(out_path, depth.clamp(min=1e-4).cpu().numpy().astype(np.float32))


@torch.no_grad()
def run_vggt(image_paths, out_dir, model_path, device):
    tp_vggt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "vggt")
    if os.path.isdir(tp_vggt) and tp_vggt not in sys.path:
        sys.path.insert(0, tp_vggt)
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(model_path or "facebook/VGGT-1B").to(device).eval()
    to_tensor = transforms.ToTensor()
    for img_path in tqdm(image_paths, desc="Extracting depth (VGGT)"):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(out_dir, f"{stem}.npy")
        if os.path.isfile(out_path):
            continue

        img_pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img_pil.size
        target_w = 518
        target_h = max(14, round((orig_h * target_w / orig_w) / 14) * 14)
        img_resized = img_pil.resize((target_w, target_h), Image.Resampling.BICUBIC)
        tensor = to_tensor(img_resized).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 3, H, W]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            predictions = model(tensor)
        depth = predictions["depth"][0, 0, :, :, 0].float()
        depth = F.interpolate(depth[None, None], size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0]
        np.save(out_path, depth.clamp(min=1e-4).cpu().numpy().astype(np.float32))


@torch.no_grad()
def run_depth_anything_v2(image_paths, out_dir, model_path, device):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo = model_path or "depth-anything/Depth-Anything-V2-Large-hf"
    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForDepthEstimation.from_pretrained(repo).to(device).eval()

    for img_path in tqdm(image_paths, desc="Extracting depth (Depth-Anything-V2)"):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(out_dir, f"{stem}.npy")
        if os.path.isfile(out_path):
            continue

        img_pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img_pil.size
        inputs = processor(images=img_pil, return_tensors="pt").to(device)
        outputs = model(**inputs)
        # Depth-Anything-V2 outputs relative disparity; convert to positive depth
        disp = outputs.predicted_depth
        disp = F.interpolate(disp.unsqueeze(1), size=(orig_h, orig_w), mode="bicubic", align_corners=False).squeeze()
        disp = disp - disp.min()
        depth = 1.0 / (disp + 1e-4)
        np.save(out_path, depth.cpu().numpy().astype(np.float32))


def main():
    parser = argparse.ArgumentParser("Extract monocular depth maps for GeoLaV Stage I novel-view synthesis")
    parser.add_argument("--data_path", type=str, required=True, help="Directory of input RGB images (e.g., data/coco/train2014)")
    parser.add_argument("--output_path", type=str, required=True, help="Directory to save per-image .npy depth maps")
    parser.add_argument("--model", type=str, default="pi3", choices=["pi3", "vggt", "depth_anything_v2"],
                        help="Feed-forward geometry / monocular depth model (paper Sec. 3.2)")
    parser.add_argument("--model_path", type=str, default="", help="Optional HuggingFace repo ID or local checkpoint path")
    parser.add_argument("--refcoco_dir", type=str, default=None,
                        help="Optional path to COCO/RefCOCO dir to process only RefCOCO/+/g images")
    parser.add_argument("--selected_images_file", type=str, default=None,
                        help="Optional txt file listing specific image stems to process")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    image_paths = collect_image_paths(args.data_path, args.refcoco_dir, args.selected_images_file)
    print(f"[ExtractDepth] Found {len(image_paths)} images to process with {args.model}.")

    if args.model == "pi3":
        run_pi3(image_paths, args.output_path, args.model_path, args.device)
    elif args.model == "vggt":
        run_vggt(image_paths, args.output_path, args.model_path, args.device)
    elif args.model == "depth_anything_v2":
        run_depth_anything_v2(image_paths, args.output_path, args.model_path, args.device)


if __name__ == "__main__":
    main()
