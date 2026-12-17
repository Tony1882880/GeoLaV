# Installation Guide

This guide covers setting up the environment for **GeoLaV** (training, evaluation, and Stage I novel-view synthesis).

## 1. Base Environment

We recommend Python 3.10+ with PyTorch 2.4+ and CUDA 12.1+ (tested on 4× NVIDIA A100 80GB GPUs).

```bash
conda create -n geolav python=3.10 -y
conda activate geolav

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.1)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# Install core GeoLaV dependencies
pip install -r requirements.txt

# Download spaCy English model (only needed if --motion_prompt is enabled)
python -m spacy download en_core_web_sm
```

> **Note:** `transformers>=4.56.0` is required to load `facebook/dinov3-vitl16-pretrain-lvd1689m` via `AutoModel`.

## 2. Install 3D Teacher Model (Stage II & Optional Stage I Depth Extraction)

GeoLaV Stage II uses frozen **π³** (`Pi3`, default) or optionally **VGGT** as the 3D-aware teacher. To respect upstream licensing, we do not vendor teacher source code in this repository; install them from their official repositories:

### Option A: π³ (Default 3D Teacher in Paper)

```bash
git clone https://github.com/yyfz/Pi3.git third_party/Pi3
pip install plyfile safetensors
```

> GeoLaV automatically adds `third_party/Pi3` to `sys.path` when present. If you clone Pi3 elsewhere, add its root directory to `PYTHONPATH`.

### Option B: VGGT (Optional 3D Teacher for Ablations)

```bash
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
pip install -e third_party/vggt
```

## 3. Dependencies for Stage I Novel-View Synthesis (`data_generation/`)

Only needed if you synthesize Stage I novel-view pseudo-videos from scratch:

```bash
pip install -r data_generation/requirements.txt

# Install PyTorch3D matching your PyTorch and CUDA versions:
# See https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
```

## 4. Pretrained Backbone & Teacher Weights

- **SAM2-Base+** (`sam2_hiera_base_plus.pt`) and **RoBERTa-base** (`roberta.base`) are downloaded automatically into `pretrain/` on first run.
- **DINOv3-ViT-L** (`facebook/dinov3-vitl16-pretrain-lvd1689m`) is loaded via HuggingFace `transformers`. Note that Meta's DINOv3 weights on HuggingFace may require accepting the license and authenticating with `huggingface-cli login`.
- **π³** (`yyfz233/Pi3`) and **L2M-Inpainting** (`Liangyingping/L2M-Inpainting`) are downloaded automatically from HuggingFace Hub on first run.

### Offline / Local Weight Usage

If running on a compute cluster without internet access, download the HuggingFace repositories locally beforehand and pass their local directory paths via CLI flags:

```bash
--roberta_path /path/to/roberta-base \
--vfm_teacher /path/to/dinov3-vitl16-pretrain-lvd1689m \
--teacher_3d_path /path/to/Pi3
```
