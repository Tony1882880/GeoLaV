"""
Monocular Novel-View Image Synthesis for GeoLaV Stage I (ECCV 2026, Sec. 3.2, Figs. 3 & 4, Sec. 4.1).

Pipeline:
  1. Load single RGB image I_mon and its estimated dense depth map D_raw (.npy).
  2. Apply random affine scale/bias jitter D = a * D_raw + b (Eq. 5) to model scale ambiguity.
  3. Lift RGB-D to a 3D mesh with a sampled camera intrinsic matrix K.
  4. Sample a continuous camera trajectory across `num_views` (default: 5) viewpoints
     following linear, piecewise-linear (polyline), or curved (quadratic Bezier) motion (Fig. 4).
  5. Render novel views & occlusion masks M via RGBD mesh reprojection.
  6. Inpaint disoccluded regions via M_inpaint (Eq. 6, Liangyingping/L2M-Inpainting) and
     resize back to original (W, H), saving to <output_path>/image_novel_{1..K}/<name>.png.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np
import torch
import torchvision
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from warp_utils import RGBDRenderer, transformation_from_parameters


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


class ContinuousTrajectoryGenerator:
    """Generates continuous 6-DoF camera trajectories: linear, piecewise-linear, or curved (Fig. 4)."""

    def __init__(self, trans_range: dict):
        self.trans_range = trans_range

    def _sample_pose(self):
        def rand_val(r):
            return (np.random.rand() * 2.0 - 1.0) * r

        axis = np.array([
            rand_val(math.pi / self.trans_range["a"]),
            rand_val(math.pi / self.trans_range["b"]),
            rand_val(math.pi / self.trans_range["c"]),
        ], dtype=np.float32)
        trans = np.array([
            rand_val(self.trans_range["x"]),
            rand_val(self.trans_range["y"]),
            rand_val(self.trans_range["z"]),
        ], dtype=np.float32)
        return axis, trans

    def sample_trajectory(self, num_views: int = 5, mode: str = "random", device: str = "cuda"):
        """
        Returns:
            cam_ext_list: list of `num_views` tensors of shape [1, 3, 4] (excluding identity start frame).
        """
        if mode == "random":
            mode = np.random.choice(["linear", "polyline", "curved"])

        p_start = (np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
        p_end = self._sample_pose()

        # Construct a lateral offset control point for polyline / curved trajectories
        vec = p_end[1] - p_start[1]
        perp = np.array([-vec[1], vec[0], 0.0], dtype=np.float32)
        norm_perp = np.linalg.norm(perp)
        perp = perp / norm_perp if norm_perp > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        mid_trans = 0.5 * (p_start[1] + p_end[1]) + (np.random.rand() * 2.0 - 1.0) * self.trans_range["x"] * perp
        mid_axis, _ = self._sample_pose()
        p_mid = (mid_axis, mid_trans)

        # Sample num_views non-zero points along t in (0, 1]
        ts = np.linspace(0.0, 1.0, num_views + 1)[1:]
        cam_ext_list = []

        for t in ts:
            if mode == "linear":
                axis = p_start[0] * (1.0 - t) + p_end[0] * t
                trans = p_start[1] * (1.0 - t) + p_end[1] * t
            elif mode == "polyline":
                if t <= 0.5:
                    sub_t = t * 2.0
                    axis = p_start[0] * (1.0 - sub_t) + p_mid[0] * sub_t
                    trans = p_start[1] * (1.0 - sub_t) + p_mid[1] * sub_t
                else:
                    sub_t = (t - 0.5) * 2.0
                    axis = p_mid[0] * (1.0 - sub_t) + p_end[0] * sub_t
                    trans = p_mid[1] * (1.0 - sub_t) + p_end[1] * sub_t
            elif mode == "curved":
                axis = ((1.0 - t) ** 2) * p_start[0] + 2.0 * (1.0 - t) * t * p_mid[0] + (t ** 2) * p_end[0]
                trans = ((1.0 - t) ** 2) * p_start[1] + 2.0 * (1.0 - t) * t * p_mid[1] + (t ** 2) * p_end[1]
            else:
                raise ValueError(f"Unsupported trajectory mode: {mode}")

            axis_t = torch.from_numpy(axis).view(1, 1, 3).float().to(device)
            trans_t = torch.from_numpy(trans).view(1, 1, 3).float().to(device)
            T_mat = transformation_from_parameters(axis_t, trans_t)  # [1, 4, 4]
            cam_ext_list.append(T_mat[:, :-1])  # [1, 3, 4]

        return cam_ext_list


class MonocularNovelViewDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        depth_root: str,
        render_size: int = 512,
        refcoco_dir: str = None,
        selected_images_file: str = None,
        depth_scale_range=(0.85, 1.15),
        depth_bias_range=(-0.05, 0.05),
    ):
        self.data_root = data_root
        self.depth_root = depth_root
        self.render_size = render_size
        self.depth_scale_range = depth_scale_range
        self.depth_bias_range = depth_bias_range

        valid_stems = None
        if selected_images_file and os.path.isfile(selected_images_file):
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

        self.image_paths = []
        for fname in sorted(os.listdir(data_root)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(fname)[0]
            if valid_stems is not None and stem not in valid_stems:
                continue
            if os.path.isfile(os.path.join(depth_root, f"{stem}.npy")):
                self.image_paths.append(os.path.join(data_root, fname))

        print(f"[NovelViewSynth] Found {len(self.image_paths)} RGB+Depth pairs.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        depth_path = os.path.join(self.depth_root, f"{stem}.npy")

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        orig_h, orig_w = image.shape[:2]

        depth = np.load(depth_path).astype(np.float32)
        if depth.ndim == 3:
            depth = depth.squeeze()

        # Eq. (5): D = a * M_geo(I_mon) + b to simulate monocular scale ambiguity
        a = np.random.uniform(*self.depth_scale_range)
        b = np.random.uniform(*self.depth_bias_range)
        depth = np.clip(a * depth + b, 1e-4, None)
        disp = 1.0 / (depth + 1e-8)

        image_resized = cv2.resize(image, (self.render_size, self.render_size), interpolation=cv2.INTER_LINEAR)
        disp_resized = cv2.resize(disp, (self.render_size, self.render_size), interpolation=cv2.INTER_LINEAR)

        d_min, d_max = disp_resized.min(), disp_resized.max()
        disp_norm = (disp_resized - d_min) / (d_max - d_min + 1e-8)

        img_t = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
        disp_t = torch.from_numpy(disp_norm).unsqueeze(0).float() + 0.001

        focal = float(0.45 + np.random.random() * 0.3)
        K = torch.tensor([[focal, 0.0, 0.5], [0.0, focal, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)

        return {
            "rgb": img_t,
            "disp": disp_t,
            "K": K,
            "image_name": stem,
            "orig_H": orig_h,
            "orig_W": orig_w,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Synthesize geometry-consistent novel-view pseudo-videos for GeoLaV Stage I.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_path", type=str, required=True, help="Directory of input RGB images (e.g., data/coco/train2014)")
    parser.add_argument("--depth_path", type=str, required=True, help="Directory of precomputed .npy depth maps")
    parser.add_argument("--output_path", type=str, required=True, help="Output root directory (e.g., data/coco/train2014_novel)")
    parser.add_argument("--num_views", type=int, default=5, help="Number of novel views to synthesize per image (paper: 5)")
    parser.add_argument("--trajectory", type=str, default="random", choices=["random", "linear", "polyline", "curved"],
                        help="Continuous camera trajectory pattern (Fig. 4)")
    parser.add_argument("--render_size", type=int, default=512, help="Internal rendering & inpainting resolution")
    parser.add_argument("--inpaint_model", type=str, default="Liangyingping/L2M-Inpainting",
                        help="HuggingFace repo ID or local path for occlusion inpainting pipeline (Eq. 6)")
    parser.add_argument("--refcoco_dir", type=str, default=None,
                        help="Optional path to COCO/RefCOCO dir to synthesize only RefCOCO/+/g images")
    parser.add_argument("--selected_images_file", type=str, default=None,
                        help="Optional txt file listing specific image stems to synthesize")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device")
    args = parser.parse_args()

    setup_seed(args.seed)
    device = args.device

    for k in range(1, args.num_views + 1):
        os.makedirs(os.path.join(args.output_path, f"image_novel_{k}"), exist_ok=True)

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.inpaint_model,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    prompt = (
        "a realistic, high-quality photograph, natural lighting, uncluttered background, "
        "no text, no watermark"
    )
    negative_prompt = (
        "any text, letters, words, captions, subtitles, handwriting, watermark, logo, brand name, "
        "signature, stamp, typography, fonts, numbers, symbols, barcode, QR code, label, sticker, "
        "tag, signage, artifacts, jpeg artifacts, noisy, blurry, distorted, deformed, low quality"
    )

    renderer = RGBDRenderer(device)
    traj_gen = ContinuousTrajectoryGenerator(
        trans_range={"x": 0.1, "y": 0.1, "z": 0.1, "a": 30, "b": 30, "c": 30}
    )
    dataset = MonocularNovelViewDataset(
        data_root=args.data_path,
        depth_root=args.depth_path,
        render_size=args.render_size,
        refcoco_dir=args.refcoco_dir,
        selected_images_file=args.selected_images_file,
    )

    for idx in tqdm(range(len(dataset)), desc="Synthesizing novel views"):
        sample = dataset[idx]
        image_name = sample["image_name"]
        out_paths = [
            os.path.join(args.output_path, f"image_novel_{k}", f"{image_name}.png")
            for k in range(1, args.num_views + 1)
        ]
        if all(os.path.isfile(p) for p in out_paths):
            continue

        rgb = sample["rgb"].unsqueeze(0).to(device)
        disp = sample["disp"].unsqueeze(0).to(device)
        K = sample["K"].unsqueeze(0).to(device)
        rgbd = torch.cat([rgb, disp], dim=1)

        mesh = renderer.construct_mesh(rgbd, K, torch.ones_like(disp), normalize_depth=True)
        cam_ext_list = traj_gen.sample_trajectory(
            num_views=args.num_views, mode=args.trajectory, device=device
        )

        for k, cam_ext in enumerate(cam_ext_list):
            warp_image, _, warp_mask, _ = renderer.render_mesh(mesh, K, cam_ext)
            occl_mask = (warp_mask < 0.5).float()
            warp_image = torch.clip(warp_image, 0.0, 1.0)

            init_pil = torchvision.transforms.functional.to_pil_image(warp_image[0].cpu())
            mask_pil = torchvision.transforms.functional.to_pil_image(occl_mask[0].cpu())

            inpaint_pil = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_pil,
                mask_image=mask_pil,
            ).images[0]

            # Resize back to original COCO image dimensions
            inpaint_resized = inpaint_pil.resize(
                (sample["orig_W"], sample["orig_H"]), Image.Resampling.BILINEAR
            )
            inpaint_resized.save(out_paths[k])


if __name__ == "__main__":
    main()
