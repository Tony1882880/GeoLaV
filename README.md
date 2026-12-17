<div align="center">

# GeoLaV: Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation

**[ECCV 2026]**

[Tianyu Zhu](https://github.com/Tony1882880)\*, Yingping Liang\*, Hesong Li, Ying Fu†

Beijing Institute of Technology, Beijing, China
<br>
<sub>\* Equal contribution &nbsp;·&nbsp; † Corresponding author &nbsp;·&nbsp; `{zhutianyu, liangyingping, lihesong2, fuying}@bit.edu.cn`</sub>

[![ECCV 2026](https://img.shields.io/badge/ECCV-2026-blue.svg)](https://link.springer.com/chapter/10.1007/978-3-032-37252-9_24)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24464-b31b1b.svg)](https://arxiv.org/abs/2606.24464)
[![Springer](https://img.shields.io/badge/Springer-LNCS%2017017-0176c3.svg)](https://link.springer.com/chapter/10.1007/978-3-032-37252-9_24)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

</div>

---

## Overview

**GeoLaV** (*Geometry-enhanced Language-guided Video segmentation*) is a two-stage framework that injects 3D geometric priors into text-driven Referring Video Object Segmentation (RVOS) without adding any parameters or computational overhead at inference:

1. **Stage I — Monocular Geometry Pretraining (MGP):** Synthesizes geometry-consistent multi-view pseudo-videos (5 novel views along continuous camera trajectories) from single-view images (COCO / RefCOCO/+/g) and aligns memory-attention features with a frozen visual foundation model (**DINOv3-ViT-L**) via cosine similarity supervision.
2. **Stage II — Geometry-Aware Distillation (GAD):** Fine-tunes on real video benchmarks (**Ref-YouTube-VOS**, **MeViS**) while transferring 3D structural priors from a frozen 3D-aware teacher (**$\pi^3$**) alongside **DINOv3-ViT-L** through lightweight training-only projection heads.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="GeoLaV Framework Overview"/>
</p>

---

## Main Results

### Full Framework (Table 1)

GeoLaV achieves state-of-the-art performance among non-Large VLM methods across all three standard RVOS benchmarks with only **202M** parameters at inference (projection heads and teachers are discarded after training).

| Method | Total Params | Ref-YouTube-VOS (J&F / J / F) | Ref-DAVIS17 (J&F / J / F) | MeViS (J&F / J / F) |
| :--- | :---: | :---: | :---: | :---: |
| ReferFormer | 237M | 62.9 / 61.3 / 64.6 | 61.1 / 58.1 / 64.1 | 31.0 / 29.8 / 32.2 |
| SOC | 220M | 66.0 / 64.1 / 67.9 | 64.2 / 61.0 / 67.4 | — |
| DsHmp | 339M / 272M | 67.1 / 65.0 / 69.1 | 64.9 / 61.7 / 68.1 | 46.4 / 43.0 / 49.8 |
| MUTR | 250M | 67.5 / 65.4 / 69.6 | 66.4 / 62.8 / 70.0 | — |
| SSA | 474M | 64.3 / 62.2 / 66.4 | 67.3 / 64.0 / 70.7 | 48.6 / 44.0 / 53.2 |
| SAMWISE | 202M | 69.2 / 67.8 / 70.6 | 70.6 / 67.4 / 73.5 | 49.5 / 46.6 / 52.4 |
| ReferDINO | 230M | 69.3 / 67.0 / 71.5 | 68.9 / 65.1 / 72.9 | 49.3 / 44.7 / 53.9 |
| **GeoLaV (Ours)** | **202M** | **70.5 / 69.1 / 71.8** | **72.5 / 69.9 / 75.2** | **50.0 / 47.4 / 52.9** |

### Zero-Shot Generalization after Stage I Pretraining (Table 2)

Trained solely on image segmentation data (**RefCOCO/+/g**) with Monocular Geometry Pretraining and evaluated zero-shot on video benchmarks:

| Method | Ref-YouTube-VOS (J&F / J / F) | MeViS (J&F / J / F) |
| :--- | :---: | :---: |
| ReMamber | 35.1 / 35.3 / 35.0 | 26.5 / 24.6 / 28.4 |
| LAVT | 28.6 / 28.9 / 28.4 | 21.8 / 22.2 / 21.6 |
| SAMWISE | 31.9 / 31.2 / 32.6 | 26.4 / 24.6 / 28.1 |
| **GeoLaV (Stage I only)** | **47.0 / 46.9 / 47.2** | **31.6 / 29.6 / 33.6** |

### Ablation Study (Table 3)

| Setting | Stage I | Stage II | Ref-YouTube-VOS (J&F / J / F) |
| :--- | :---: | :---: | :---: |
| Vanilla Model | Base | Base | 65.1 / 63.1 / 66.9 |
| + Planar Augmentation | Planar | Base | 66.5 / 64.5 / 67.6 |
| + MGP (Ours) | MGP | Base | 67.2 / 66.1 / 68.0 |
| + GAD (Ours) | Base | GAD | 67.5 / 66.2 / 68.9 |
| **Full Model (Ours)** | **MGP** | **GAD** | **70.5 / 69.1 / 71.8** |

---

## Model Zoo

| Model | Training Stage | Ref-YouTube-VOS | Ref-DAVIS17 | MeViS | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GeoLaV-Stage1` | MGP (RefCOCO/+/g) | 47.0 (zero-shot) | — | 31.6 (zero-shot) | *Coming soon* |
| `GeoLaV-RefYTVOS` | MGP + GAD (Ref-YouTube-VOS) | **70.5** | **72.5** | — | *Coming soon* |
| `GeoLaV-MeViS` | MGP + GAD (MeViS) | — | — | **50.0** | *Coming soon* |

---

## Getting Started

### 1. Installation

Please follow [docs/INSTALL.md](docs/INSTALL.md) to install PyTorch, core dependencies (`transformers>=4.56.0` for DINOv3), the frozen 3D teacher ($\pi^3$ / optional VGGT), and optional Stage I novel-view synthesis dependencies (`pytorch3d`, `diffusers`).

### 2. Data Preparation

Please follow [docs/DATA.md](docs/DATA.md) to prepare **COCO / RefCOCO/+/g**, **Ref-YouTube-VOS**, **Ref-DAVIS17**, and **MeViS**.

### 3. Stage I: Novel-View Synthesis & Monocular Geometry Pretraining (MGP)

<p align="center">
  <img src="assets/novel_pipeline.png" width="90%" alt="Novel-View Synthesis Pipeline"/>
</p>

1. **Synthesize 5 novel views per COCO image** (linear, piecewise-linear, and curved camera trajectories):
   ```bash
   bash scripts/generate_stage1_data.sh
   ```
2. **Run Stage I Pretraining** on RefCOCO/+/g (6 epochs, initial lr $1 \times 10^{-4}$ decayed to $2 \times 10^{-5}$, DINOv3-ViT-L teacher, 4× A100 GPUs):
   ```bash
   bash scripts/train_stage1.sh
   ```

### 4. Stage II: Geometry-Aware Distillation (GAD)

Initialize from the Stage I pretrained checkpoint and fine-tune with dual frozen teachers ($\pi^3$ + DINOv3-ViT-L):

- **Ref-YouTube-VOS** (4 epochs, lr $2 \times 10^{-6}$; also used to evaluate Ref-DAVIS17):
  ```bash
  bash scripts/train_stage2_ytvos.sh output/geolav_stage1_mgp/checkpoint.pth
  ```
- **MeViS** (2 epochs, lr $2 \times 10^{-6}$):
  ```bash
  bash scripts/train_stage2_mevis.sh output/geolav_stage1_mgp/checkpoint.pth
  ```

> **Optional VGGT Ablation:** Pass `TEACHER_3D=vggt` to `train_stage2_ytvos.sh` or `train_stage2_mevis.sh` (or `--teacher_3d vggt` to `main_stage2.py`).

### 5. Evaluation & Demo

```bash
# Ref-YouTube-VOS (creates output/<exp>/Annotations.zip for CodaLab submission)
bash scripts/eval_all.sh ytvos output/geolav_stage2_ytvos/model_inference.pth eval_ytvos

# Ref-DAVIS17 (evaluated using the Ref-YouTube-VOS model)
bash scripts/eval_all.sh davis output/geolav_stage2_ytvos/model_inference.pth eval_davis

# MeViS (valid split for server submission, or valid_u for local evaluation)
bash scripts/eval_all.sh mevis output/geolav_stage2_mevis/model_inference.pth eval_mevis valid
bash scripts/eval_all.sh mevis output/geolav_stage2_mevis/model_inference.pth eval_mevis_u valid_u
```

Run qualitative inference on a custom video or frame directory:

```bash
python inference_demo.py \
    --resume output/geolav_stage2_ytvos/model_inference.pth \
    --input_path /path/to/video.mp4 \
    --text_prompts "the giraffe on the right"
```

---

## Repository Structure

```text
GeoLaV/
├── assets/                     # Paper figures
├── data_generation/            # Stage I monocular depth extraction & novel-view synthesis
│   ├── extract_depth.py
│   ├── generate_novel_views.py
│   ├── warp_utils.py
│   └── requirements.txt
├── datasets/                   # RefCOCO/+/g (with novel views), Ref-YouTube-VOS, Ref-DAVIS17, MeViS
├── davis2017/                  # Official DAVIS17 evaluation suite
├── docs/                       # Installation & data preparation guides
├── fairseq/                    # RoBERTa encoder modules
├── models/                     # GeoLaV architecture, SAM2 backbone, CMT adapters, CME, distillation heads
│   ├── geolav.py               # Unified Stage I (MGP) & Stage II (GAD) model
│   ├── geolav_base.py          # Inference-only architecture (202M params, zero teacher overhead)
│   └── ...
├── scripts/                    # Reproducible training, data generation, and evaluation scripts
├── tools/                      # Dataset converters, colormap, evaluation metrics
├── util/                       # Distributed training and tensor utilities
├── main_stage1.py              # Stage I training & RIS evaluation entry point
├── main_stage2.py              # Stage II training entry point
├── engine.py                   # Training and evaluation loops
├── opts.py                     # Unified CLI arguments
├── inference_ytvos.py          # Ref-YouTube-VOS inference
├── inference_davis.py          # Ref-DAVIS17 inference & evaluation
├── inference_mevis.py          # MeViS inference & valid_u evaluation
└── inference_demo.py           # Custom video/image demo
```

---

## Citation

If you find GeoLaV useful for your research, please consider citing our paper:

```bibtex
@inproceedings{zhu2026geolav,
  title     = {Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation},
  author    = {Zhu, Tianyu and Liang, Yingping and Li, Hesong and Fu, Ying},
  booktitle = {European Conference on Computer Vision (ECCV)},
  series    = {Lecture Notes in Computer Science},
  volume    = {17017},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-37252-9_24}
}
```

```bibtex
@article{zhu2026geolav_arxiv,
  title   = {Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation},
  author  = {Zhu, Tianyu and Liang, Yingping and Li, Hesong and Fu, Ying},
  journal = {arXiv preprint arXiv:2606.24464},
  year    = {2026}
}
```

---

## License & Acknowledgements

The GeoLaV codebase is released under the [Apache License 2.0](LICENSE). External pretrained models and optional dependencies installed separately—including [SAM 2](https://github.com/facebookresearch/sam2), [DINOv3](https://github.com/facebookresearch/dinov3), [$\pi^3$](https://github.com/yyfz/Pi3), [VGGT](https://github.com/facebookresearch/vggt), and [L2M-Inpainting](https://huggingface.co/Liangyingping/L2M-Inpainting)—are governed by their respective licenses.

This work was supported by the National Natural Science Foundation of China (62331006, 625B2026) and the Fundamental Research Funds for the Central Universities. We thank the open-source community for foundational models and benchmarks including SAM 2, DINOv3, $\pi^3$, VGGT, L2M, DETR, ReferFormer, Ref-YouTube-VOS, Ref-DAVIS17, and MeViS.
