<div align="center">

<h1>Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation</h1>

<p>
  <a href="https://github.com/Tony1882880"><strong>Tianyu Zhu</strong></a><sup>*</sup> &nbsp;&middot;&nbsp;
  <strong>Yingping Liang</strong><sup>*</sup> &nbsp;&middot;&nbsp;
  <strong>Hesong Li</strong> &nbsp;&middot;&nbsp;
  <a href="https://github.com/ying-fu/"><strong>Ying Fu</strong></a><sup>&dagger;</sup>
</p>

<p>
  <strong>Beijing Institute of Technology</strong> &nbsp;|&nbsp; <strong>ECCV 2026</strong> (LNCS 17017)<br>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author &nbsp;&middot;&nbsp; <code>{zhutianyu, liangyingping, lihesong2, fuying}@bit.edu.cn</code></sub>
</p>

<p>
  <a href="https://link.springer.com/chapter/10.1007/978-3-032-37252-9_24"><img src="https://img.shields.io/badge/ECCV%202026-Springer%20LNCS%2017017-0176c3?style=flat-square&logo=springer&logoColor=white" alt="ECCV 2026 Springer"></a>
  <a href="https://arxiv.org/abs/2606.24464"><img src="https://img.shields.io/badge/arXiv-2606.24464-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="#model-zoo"><img src="https://img.shields.io/badge/Model%20Zoo-Checkpoints-ff9d00?style=flat-square&logo=huggingface&logoColor=white" alt="Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.4+-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#method">Method</a> &nbsp;&bull;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&bull;&nbsp;
  <a href="#visualizations">Visualizations</a> &nbsp;&bull;&nbsp;
  <a href="#model-zoo">Model Zoo</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br>

<img src="assets/teaser.png" width="100%" alt="GeoLaV Teaser"/>

<p>
  <em><strong>GeoLaV</strong> infuses 3D geometric priors into text-driven Referring Video Object Segmentation (RVOS) via Monocular Geometry Pretraining (Stage I) and 3D Geometry-Aware Distillation (Stage II), achieving <strong>+15.1 J&amp;F</strong> zero-shot gain and <strong>SOTA</strong> performance across benchmarks with <strong>zero inference overhead</strong>.</em>
</p>

</div>

---

## 🔥 News

- **[2026.12]** Official training, novel-view synthesis, and evaluation codebase released!
- **[2026.08]** Our paper is published in **ECCV 2026 Proceedings** ([Springer LNCS 17017](https://link.springer.com/chapter/10.1007/978-3-032-37252-9_24)).
- **[2026.06]** Paper preprint released on [arXiv:2606.24464](https://arxiv.org/abs/2606.24464).

---

<a id="highlights"></a>

## ✨ Highlights

> [!TIP]
> **Why GeoLaV?** Existing RVOS methods rely on 2D image/video datasets with naive segmentation losses, overlooking inter-frame 3D geometric consistency. GeoLaV bridges 2D video segmentation and 3D structural reasoning in two stages—while discarding all teachers and projection heads after training (**202M params, 0 extra FLOPs at inference**).

- **Strong Zero-Shot Transfer:** Pretraining solely on single-image datasets (**RefCOCO/+/g**) with synthesized novel-view sequences already yields **47.0 J&amp;F** on Ref-YouTube-VOS (**+15.1** over baseline) and **31.6 J&amp;F** on MeViS (**+5.2**).
- **State-of-the-Art RVOS Accuracy:** Ranks **1st** among non-Large VLM methods across **Ref-YouTube-VOS (70.5 J&amp;F)**, **Ref-DAVIS17 (72.5 J&amp;F)**, and **MeViS (50.0 J&amp;F)**—competitive with 7B-parameter VLM methods at **35× smaller model size**.
- **Zero Inference Overhead:** Both frozen teachers (**DINOv3-ViT-L** and **π³**) and lightweight MLP projection heads are strictly training-only.

---

<a id="method"></a>

## 🏗️ Method

<p align="center">
  <img src="assets/framework.png" width="100%" alt="GeoLaV Framework Overview"/>
</p>

<div align="center">

| Stage | Training Data | Frozen Teacher(s) | Objective | Schedule (4&times;&nbsp;A100) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage&nbsp;I (MGP)** | RefCOCO/+/g + 5 novel views/img | DINOv3&#8209;ViT&#8209;L | Frame&#8209;0 Seg + VFM Cosine | 6&nbsp;ep, lr `1e-4`&rarr;`2e-5` |
| **Stage&nbsp;II (GAD)** | Ref&#8209;YouTube&#8209;VOS / MeViS | **&pi;&sup3;** + DINOv3&#8209;ViT&#8209;L | Video Seg + Dual Cosine | 4 / 2&nbsp;ep, lr `2e-6` |

</div>

<details>
<summary><strong>📸 View Stage I Novel-View Synthesis Pipeline &amp; Continuous Trajectory Examples (Figs. 3 &amp; 4)</strong></summary>
<br>
<p align="center">
  <img src="assets/novel_pipeline.png" width="92%" alt="Novel-View Synthesis Pipeline"/>
  <br>
  <em><strong>Figure 3:</strong> Depth estimation &rarr; 3D lifting &rarr; continuous rigid camera transformation &rarr; occlusion inpainting.</em>
</p>
<p align="center">
  <img src="assets/novel_examples.png" width="92%" alt="Synthesized Novel-View Sequences"/>
  <br>
  <em><strong>Figure 4:</strong> Synthesized 5-view sequences under linear, piecewise-linear, and curved camera trajectories.</em>
</p>
</details>

---

<a id="benchmarks"></a>

## 📊 Benchmarks

### Main Results on RVOS Benchmarks (Table 1)

<div align="center">

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Params</th>
      <th colspan="3" align="center">Ref&#8209;YouTube&#8209;VOS</th>
      <th colspan="3" align="center">Ref&#8209;DAVIS17</th>
      <th colspan="3" align="center">MeViS</th>
    </tr>
    <tr>
      <th align="center">J&amp;F</th><th align="center">J</th><th align="center">F</th>
      <th align="center">J&amp;F</th><th align="center">J</th><th align="center">F</th>
      <th align="center">J&amp;F</th><th align="center">J</th><th align="center">F</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="11" align="center"><em>Large VLM-based Methods (for reference)</em></td>
    </tr>
    <tr>
      <td>VISA&#8209;13B</td><td align="center">13B</td>
      <td align="center">63.0</td><td align="center">61.4</td><td align="center">64.7</td>
      <td align="center">67.0</td><td align="center">73.8</td><td align="center">70.4</td>
      <td align="center">44.5</td><td align="center">41.8</td><td align="center">47.1</td>
    </tr>
    <tr>
      <td>GLUS<sup>A</sup></td><td align="center">7B</td>
      <td align="center">67.3</td><td align="center">65.5</td><td align="center">69.0</td>
      <td align="center">&mdash;</td><td align="center">&mdash;</td><td align="center">&mdash;</td>
      <td align="center">51.3</td><td align="center">48.5</td><td align="center">54.2</td>
    </tr>
    <tr>
      <td colspan="11" align="center"><em>Non-Large VLM-based Methods</em></td>
    </tr>
    <tr>
      <td>ReferFormer</td><td align="center">237M</td>
      <td align="center">62.9</td><td align="center">61.3</td><td align="center">64.6</td>
      <td align="center">61.1</td><td align="center">58.1</td><td align="center">64.1</td>
      <td align="center">31.0</td><td align="center">29.8</td><td align="center">32.2</td>
    </tr>
    <tr>
      <td>SOC</td><td align="center">220M</td>
      <td align="center">66.0</td><td align="center">64.1</td><td align="center">67.9</td>
      <td align="center">64.2</td><td align="center">61.0</td><td align="center">67.4</td>
      <td align="center">&mdash;</td><td align="center">&mdash;</td><td align="center">&mdash;</td>
    </tr>
    <tr>
      <td>DsHmp</td><td align="center">339M/272M</td>
      <td align="center">67.1</td><td align="center">65.0</td><td align="center">69.1</td>
      <td align="center">64.9</td><td align="center">61.7</td><td align="center">68.1</td>
      <td align="center">46.4</td><td align="center">43.0</td><td align="center">49.8</td>
    </tr>
    <tr>
      <td>MUTR</td><td align="center">250M</td>
      <td align="center">67.5</td><td align="center">65.4</td><td align="center">69.6</td>
      <td align="center">66.4</td><td align="center">62.8</td><td align="center">70.0</td>
      <td align="center">&mdash;</td><td align="center">&mdash;</td><td align="center">&mdash;</td>
    </tr>
    <tr>
      <td>SSA</td><td align="center">474M</td>
      <td align="center">64.3</td><td align="center">62.2</td><td align="center">66.4</td>
      <td align="center">67.3</td><td align="center">64.0</td><td align="center">70.7</td>
      <td align="center">48.6</td><td align="center">44.0</td><td align="center">53.2</td>
    </tr>
    <tr>
      <td>SAMWISE</td><td align="center">202M</td>
      <td align="center">69.2</td><td align="center"><u>67.8</u></td><td align="center">70.6</td>
      <td align="center"><u>70.6</u></td><td align="center"><u>67.4</u></td><td align="center"><u>73.5</u></td>
      <td align="center"><u>49.5</u></td><td align="center"><u>46.6</u></td><td align="center">52.4</td>
    </tr>
    <tr>
      <td>ReferDINO</td><td align="center">230M</td>
      <td align="center"><u>69.3</u></td><td align="center">67.0</td><td align="center"><u>71.5</u></td>
      <td align="center">68.9</td><td align="center">65.1</td><td align="center">72.9</td>
      <td align="center">49.3</td><td align="center">44.7</td><td align="center"><strong>53.9</strong></td>
    </tr>
    <tr>
      <td><strong>GeoLaV&nbsp;(Ours)</strong></td><td align="center"><strong>202M</strong></td>
      <td align="center"><strong>70.5</strong></td><td align="center"><strong>69.1</strong></td><td align="center"><strong>71.8</strong></td>
      <td align="center"><strong>72.5</strong></td><td align="center"><strong>69.9</strong></td><td align="center"><strong>75.2</strong></td>
      <td align="center"><strong>50.0</strong></td><td align="center"><strong>47.4</strong></td><td align="center"><u>52.9</u></td>
    </tr>
  </tbody>
</table>

</div>

<details>
<summary><strong>📈 Zero-Shot Transfer (Table 2) &amp; Component Ablation (Table 3)</strong></summary>
<br>

#### Zero-Shot Generalization (Trained on RefCOCO/+/g Only, Table 2)

<div align="center">

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Type</th>
      <th colspan="3" align="center">Ref-YouTube-VOS</th>
      <th colspan="3" align="center">MeViS</th>
    </tr>
    <tr>
      <th align="center">J&amp;F</th><th align="center">J</th><th align="center">F</th>
      <th align="center">J&amp;F</th><th align="center">J</th><th align="center">F</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>DETRIS</td><td align="center">Image</td>
      <td align="center">17.6</td><td align="center">17.9</td><td align="center">17.4</td>
      <td align="center">16.3</td><td align="center">16.1</td><td align="center">16.5</td>
    </tr>
    <tr>
      <td>ReMamber</td><td align="center">Image</td>
      <td align="center">35.1</td><td align="center">35.3</td><td align="center">35.0</td>
      <td align="center">26.5</td><td align="center">24.6</td><td align="center">28.4</td>
    </tr>
    <tr>
      <td>LAVT</td><td align="center">Video&nbsp;(Img&#8209;Only)</td>
      <td align="center">28.6</td><td align="center">28.9</td><td align="center">28.4</td>
      <td align="center">21.8</td><td align="center">22.2</td><td align="center">21.6</td>
    </tr>
    <tr>
      <td>SAMWISE</td><td align="center">Video&nbsp;(Img&#8209;Only)</td>
      <td align="center">31.9</td><td align="center">31.2</td><td align="center">32.6</td>
      <td align="center">26.4</td><td align="center">24.6</td><td align="center">28.1</td>
    </tr>
    <tr>
      <td><strong>GeoLaV&nbsp;(Stage&nbsp;I)</strong></td><td align="center"><strong>Video&nbsp;(Img&#8209;Only)</strong></td>
      <td align="center"><strong>47.0</strong></td><td align="center"><strong>46.9</strong></td><td align="center"><strong>47.2</strong></td>
      <td align="center"><strong>31.6</strong></td><td align="center"><strong>29.6</strong></td><td align="center"><strong>33.6</strong></td>
    </tr>
  </tbody>
</table>

</div>

#### Ablation Study on MGP &amp; GAD (Ref-YouTube-VOS, Table 3)

<div align="center">

<table>
  <thead>
    <tr>
      <th align="left">Setting</th>
      <th align="center">Stage I</th>
      <th align="center">Stage II</th>
      <th align="center">J&amp;F</th>
      <th align="center">J</th>
      <th align="center">F</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Vanilla Model</td><td align="center">Base</td><td align="center">Base</td><td align="center">65.1</td><td align="center">63.1</td><td align="center">66.9</td></tr>
    <tr><td>+ Planar Augmentation</td><td align="center">Planar</td><td align="center">Base</td><td align="center">66.5</td><td align="center">64.5</td><td align="center">67.6</td></tr>
    <tr><td>+ MGP (Ours)</td><td align="center">MGP</td><td align="center">Base</td><td align="center">67.2</td><td align="center">66.1</td><td align="center">68.0</td></tr>
    <tr><td>+ GAD (Ours)</td><td align="center">Base</td><td align="center">GAD</td><td align="center">67.5</td><td align="center">66.2</td><td align="center">68.9</td></tr>
    <tr><td><strong>Full Model (Ours)</strong></td><td align="center"><strong>MGP</strong></td><td align="center"><strong>GAD</strong></td><td align="center"><strong>70.5</strong></td><td align="center"><strong>69.1</strong></td><td align="center"><strong>71.8</strong></td></tr>
  </tbody>
</table>

</div>

</details>

---

<a id="visualizations"></a>

## 🎨 Visualizations

<p align="center">
  <img src="assets/result.png" width="100%" alt="Qualitative Comparison"/>
  <br>
  <em><strong>Qualitative Comparison (Fig. 5):</strong> GeoLaV suppresses background distractors (e.g., boat wake) and maintains stable tracking of the referred target under crowding and motion.</em>
</p>

<details>
<summary><strong>🔍 PCA Feature Representation Visualization (Dual Teachers vs. GeoLaV, Fig. 7)</strong></summary>
<br>
<p align="center">
  <img src="assets/feature.png" width="88%" alt="PCA Feature Visualization"/>
  <br>
  <em><strong>Figure 7:</strong> After Geometry-Aware Distillation, GeoLaV combines the 3D depth/structural awareness of the 3D-aware teacher with the crisp semantic boundaries of the VFM teacher.</em>
</p>
</details>

---

<a id="model-zoo"></a>

## 📦 Model Zoo

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th rowspan="2" align="left">Training</th>
      <th colspan="3" align="center">J&amp;F (%)</th>
      <th rowspan="2" align="center">Weights</th>
    </tr>
    <tr>
      <th align="center">Ref&#8209;YouTube&#8209;VOS</th>
      <th align="center">Ref&#8209;DAVIS17</th>
      <th align="center">MeViS</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>GeoLaV&#8209;Stage1</strong></td>
      <td>Stage&nbsp;I &middot; RefCOCO/+/g</td>
      <td align="center">47.0<sup>&dagger;</sup></td>
      <td align="center">&mdash;</td>
      <td align="center">31.6<sup>&dagger;</sup></td>
      <td align="center"><img src="https://img.shields.io/badge/HF%20Hub-Soon-ff9d00?style=flat-square&logo=huggingface&logoColor=white" alt="HF Hub Soon"></td>
    </tr>
    <tr>
      <td><strong>GeoLaV&#8209;RefYTVOS</strong></td>
      <td>Stage&nbsp;II &middot; Ref&#8209;YouTube&#8209;VOS</td>
      <td align="center"><strong>70.5</strong></td>
      <td align="center"><strong>72.5</strong></td>
      <td align="center">&mdash;</td>
      <td align="center"><img src="https://img.shields.io/badge/HF%20Hub-Soon-ff9d00?style=flat-square&logo=huggingface&logoColor=white" alt="HF Hub Soon"></td>
    </tr>
    <tr>
      <td><strong>GeoLaV&#8209;MeViS</strong></td>
      <td>Stage&nbsp;II &middot; MeViS</td>
      <td align="center">&mdash;</td>
      <td align="center">&mdash;</td>
      <td align="center"><strong>50.0</strong></td>
      <td align="center"><img src="https://img.shields.io/badge/HF%20Hub-Soon-ff9d00?style=flat-square&logo=huggingface&logoColor=white" alt="HF Hub Soon"></td>
    </tr>
  </tbody>
</table>

<sub><sup>&dagger;</sup> Zero-shot evaluation trained solely on single-image datasets (no video data). All checkpoints share the same <strong>202M</strong> inference architecture.</sub>

---

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Installation &amp; Data Preparation

- **Environment setup** (PyTorch 2.4+, `transformers>=4.56.0` for DINOv3, π³ / optional VGGT, and Stage I synthesis tools): see [**docs/INSTALL.md**](docs/INSTALL.md).
- **Datasets** (COCO / RefCOCO/+/g, Ref-YouTube-VOS, Ref-DAVIS17, MeViS): see [**docs/DATA.md**](docs/DATA.md).

### 2. Stage I — Novel-View Synthesis &amp; Monocular Geometry Pretraining

```bash
# 1) Synthesize 5 geometry-consistent novel views per RefCOCO/+/g image
bash scripts/generate_stage1_data.sh

# 2) Stage I pretraining (6 epochs, lr 1e-4 -> 2e-5, DINOv3-ViT-L teacher, 4x A100)
bash scripts/train_stage1.sh
```

### 3. Stage II — 3D Geometry-Aware Distillation

```bash
# Ref-YouTube-VOS (4 epochs, lr 2e-6, Pi3 + DINOv3-ViT-L; also evaluated on Ref-DAVIS17)
bash scripts/train_stage2_ytvos.sh output/geolav_stage1_mgp/checkpoint.pth

# MeViS (2 epochs, lr 2e-6, Pi3 + DINOv3-ViT-L)
bash scripts/train_stage2_mevis.sh output/geolav_stage1_mgp/checkpoint.pth
```

> [!NOTE]
> To run ablations with **VGGT** as the 3D teacher instead of **π³**, pass `TEACHER_3D=vggt` to the Stage II scripts (or `--teacher_3d vggt` to `main_stage2.py`).

### 4. Evaluation &amp; Custom Video Demo

```bash
# Ref-YouTube-VOS (exports output/<exp>/Annotations.zip for CodaLab submission)
bash scripts/eval_all.sh ytvos output/geolav_stage2_ytvos/model_inference.pth eval_ytvos

# Ref-DAVIS17 (directly evaluated with the Ref-YouTube-VOS checkpoint)
bash scripts/eval_all.sh davis output/geolav_stage2_ytvos/model_inference.pth eval_davis

# MeViS ('valid' for server submission, 'valid_u' for local evaluation)
bash scripts/eval_all.sh mevis output/geolav_stage2_mevis/model_inference.pth eval_mevis valid
bash scripts/eval_all.sh mevis output/geolav_stage2_mevis/model_inference.pth eval_mevis_u valid_u
```

Run qualitative inference on your own video or frame folder:

```bash
python inference_demo.py \
    --resume output/geolav_stage2_ytvos/model_inference.pth \
    --input_path /path/to/video.mp4 \
    --text_prompts "the second giraffe from the right"
```

<details>
<summary><strong>📁 Repository Structure</strong></summary>

```text
GeoLaV/
├── assets/                     # Paper figures and visual examples
├── data_generation/            # Stage I monocular depth extraction & novel-view synthesis
│   ├── extract_depth.py
│   ├── generate_novel_views.py
│   ├── warp_utils.py
│   └── requirements.txt
├── datasets/                   # RefCOCO/+/g (novel views), Ref-YouTube-VOS, Ref-DAVIS17, MeViS
├── davis2017/                  # Official DAVIS17 evaluation suite
├── docs/                       # Installation (INSTALL.md) & dataset (DATA.md) guides
├── fairseq/                    # RoBERTa encoder modules
├── models/                     # GeoLaV architecture (geolav.py, geolav_base.py, SAM2, adapters, CME)
├── scripts/                    # Reproducible Stage I, Stage II, data synthesis, and evaluation scripts
├── tools/                      # Dataset converters, colormap, and metrics
├── util/                       # Distributed training and tensor helpers
├── main_stage1.py              # Stage I (MGP) training & RIS evaluation
├── main_stage2.py              # Stage II (GAD) training
├── engine.py                   # Training and evaluation loops
├── opts.py                     # Unified CLI arguments
├── inference_ytvos.py          # Ref-YouTube-VOS inference
├── inference_davis.py          # Ref-DAVIS17 inference & evaluation
├── inference_mevis.py          # MeViS inference & valid_u evaluation
└── inference_demo.py           # Custom video/image demo
```

</details>

---

<a id="citation"></a>

## 📝 Citation

If you find **GeoLaV** helpful in your research, please consider giving this repository a ⭐ and citing our paper:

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

<details>
<summary><strong>arXiv BibTeX</strong></summary>

```bibtex
@article{zhu2026geolav_arxiv,
  title   = {Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation},
  author  = {Zhu, Tianyu and Liang, Yingping and Li, Hesong and Fu, Ying},
  journal = {arXiv preprint arXiv:2606.24464},
  year    = {2026}
}
```

</details>

---

## 📄 License &amp; Acknowledgements

The GeoLaV codebase is released under the [Apache License 2.0](LICENSE). External pretrained models and optional dependencies installed separately—including [SAM 2](https://github.com/facebookresearch/sam2), [DINOv3](https://github.com/facebookresearch/dinov3), [π³](https://github.com/yyfz/Pi3), [VGGT](https://github.com/facebookresearch/vggt), and [L2M-Inpainting](https://huggingface.co/Liangyingping/L2M-Inpainting)—are governed by their respective licenses.

This work was supported by the National Natural Science Foundation of China (62331006, 625B2026) and the Fundamental Research Funds for the Central Universities. We thank the open-source community for foundational models and benchmarks including SAM 2, DINOv3, π³, VGGT, L2M, DETR, ReferFormer, Ref-YouTube-VOS, Ref-DAVIS17, and MeViS.
