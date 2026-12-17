"""
RefCOCO/+/g dataset with synthesized monocular novel-view pseudo-videos
for GeoLaV Stage I: Monocular Geometry Pretraining (ECCV 2026, Sec. 3.2 & 4.1).

Each training sample stacks the original COCO image with K synthesized novel views
(default K=5 per paper Sec. 4.1) using identical spatial/photometric augmentation seeds.
"""
import os
import random as rand
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.utils.data
import torchvision
from PIL import Image

import datasets.transforms_image as T
from datasets.refexp import ConvertCocoPolysToMask


class ModulatedDetectionNovel(torchvision.datasets.CocoDetection):
    def __init__(
        self,
        img_folder: Path,
        ann_file: Path,
        novel_dir: str = "train2014_novel",
        num_novel_views: int = 5,
        transforms=None,
        return_masks: bool = True,
        selected_images_file: Optional[str] = None,
    ):
        super().__init__(img_folder, ann_file)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks)
        self.num_novel_views = num_novel_views

        root_dir = os.path.dirname(str(img_folder).rstrip("/"))
        base_novel_dir = novel_dir if os.path.isabs(novel_dir) else os.path.join(root_dir, novel_dir)
        self.novel_roots = [
            os.path.join(base_novel_dir, f"image_novel_{k}")
            for k in range(1, num_novel_views + 1)
        ]

        missing_dirs = [d for d in self.novel_roots if not os.path.isdir(d)]
        if missing_dirs:
            raise FileNotFoundError(
                f"Synthesized novel-view directories not found: {missing_dirs}.\n"
                f"Please run `data_generation/generate_novel_views.py --num_views {num_novel_views}` first "
                f"(see docs/DATA.md)."
            )

        selected_names = None
        if selected_images_file is not None:
            sel_path = (
                selected_images_file
                if os.path.isabs(selected_images_file)
                else os.path.join(root_dir, selected_images_file)
            )
            with open(sel_path, "r", encoding="utf-8") as f:
                selected_names = {line.strip() for line in f if line.strip()}

        # Keep only samples whose synthesized novel views exist on disk
        valid_ids = []
        for img_id in self.ids:
            img_info = self.coco.loadImgs(img_id)[0]
            stem = os.path.splitext(img_info["file_name"])[0]
            if selected_names is not None and stem not in selected_names:
                continue
            novel_filename = stem + ".png"
            if all(os.path.isfile(os.path.join(nr, novel_filename)) for nr in self.novel_roots):
                valid_ids.append(img_id)

        print(
            f"[RefExpNovel] Loaded {len(valid_ids)} / {len(self.ids)} referring samples "
            f"with {num_novel_views} novel views each from {base_novel_dir}"
        )
        if len(valid_ids) == 0:
            raise RuntimeError(
                f"Found 0 valid RefCOCO samples matching novel views in {base_novel_dir}. "
                f"Check that filenames match COCO train2014 stems (<stem>.png)."
            )
        self.ids = valid_ids

    def __getitem__(self, idx):
        instance_check = False
        seed = 0
        while not instance_check:
            img, target = super().__getitem__(idx)
            image_id = self.ids[idx]
            coco_img = self.coco.loadImgs(image_id)[0]
            caption = coco_img["caption"]
            dataset_name = coco_img.get("dataset_name", None)
            target = {"image_id": image_id, "annotations": target, "caption": caption}
            img, target = self.prepare(img, target)

            if self._transforms is not None:
                seed = np.random.randint(0, 2 ** 31 - 1)
                rand.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                img, target = self._transforms(img, target)

            target["dataset_name"] = dataset_name
            for extra_key in ["sentence_id", "original_img_id", "original_id", "task_id"]:
                if extra_key in coco_img:
                    target[extra_key] = coco_img[extra_key]
            target["valid"] = torch.tensor([1]) if len(target["area"]) != 0 else torch.tensor([0])

            if torch.any(target["valid"] == 1):
                instance_check = True
            else:
                idx = rand.randint(0, len(self) - 1)

        # Load synthesized novel views and apply identical spatial transforms
        novel_filename = str(Path(self.coco.loadImgs(self.ids[idx])[0]["file_name"]).with_suffix(".png"))
        frames = [img]
        for novel_root in self.novel_roots:
            novel_img = Image.open(os.path.join(novel_root, novel_filename)).convert("RGB")
            if self._transforms is not None:
                rand.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                novel_img, _ = self._transforms(novel_img, target)
            assert novel_img.shape == img.shape, (
                f"Shape mismatch between original {img.shape} and novel view {novel_img.shape} for {novel_filename}"
            )
            frames.append(novel_img)

        video = torch.stack(frames, dim=0)  # [1 + num_novel_views, 3, H, W]
        return video, target


def make_coco_transforms(image_set, max_size, use_augm):
    normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768]
    if not use_augm or image_set == 'val':
        return T.Compose([T.RandomResize([max_size], max_size=max_size), normalize])
    return T.Compose([T.RandomResize(scales, max_size=max_size), normalize])


def build(dataset_file, image_set, args):
    root = Path(args.coco_path)
    assert root.exists(), f"Provided COCO path {root} does not exist"
    base_name = dataset_file.split('_')[0]
    paths = {
        "train": (root / "train2014", root / base_name / f"instances_{base_name}_train.json"),
        "val": (root / "train2014", root / base_name / f"instances_{base_name}_val.json"),
    }
    img_folder, ann_file = paths[image_set]
    return ModulatedDetectionNovel(
        img_folder=img_folder,
        ann_file=ann_file,
        novel_dir=args.novel_dir,
        num_novel_views=args.num_novel_views,
        transforms=make_coco_transforms(image_set, args.max_size, args.augm_resize),
        return_masks=True,
        selected_images_file=args.selected_images_file,
    )
