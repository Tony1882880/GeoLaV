# Data Preparation

Create a `data/` directory at the root of `GeoLaV/` to store all datasets.

## 1. COCO & RefCOCO / RefCOCO+ / RefCOCOg (Stage I)

1. Download **COCO 2014 train images** (`train2014`) from [cocodataset.org](https://cocodataset.org/#download).
2. Download the referring expression annotations from [refer](https://github.com/lichengunc/refer).
3. Convert the referring expression annotations to COCO format:

```bash
python tools/data/convert_refexp_to_coco.py
```

### Synthesizing Stage I Novel-View Pseudo-Videos (Sec. 3.2 & 4.1)

For **Stage I (Monocular Geometry Pretraining)**, we synthesize **5 geometry-consistent novel views** per COCO image along continuous camera trajectories (linear, piecewise-linear, or curved):

```bash
# Step 1: Extract monocular depth maps (.npy) for RefCOCO/+/g images
python data_generation/extract_depth.py \
    --data_path data/coco/train2014 \
    --output_path data/coco/train2014_depth \
    --refcoco_dir data/coco \
    --model pi3

# Step 2: Synthesize 5 novel views per image with occlusion inpainting
python data_generation/generate_novel_views.py \
    --data_path data/coco/train2014 \
    --depth_path data/coco/train2014_depth \
    --output_path data/coco/train2014_novel \
    --refcoco_dir data/coco \
    --num_views 5 \
    --trajectory random
```

Expected directory structure:

```text
GeoLaV/
└── data/
    └── coco/
        ├── train2014/
        ├── train2014_depth/              # .npy depth maps (intermediate)
        ├── train2014_novel/              # Stage I synthesized views
        │   ├── image_novel_1/
        │   ├── image_novel_2/
        │   ├── image_novel_3/
        │   ├── image_novel_4/
        │   └── image_novel_5/
        ├── refcoco/
        │   ├── instances_refcoco_train.json
        │   └── instances_refcoco_val.json
        ├── refcoco+/
        │   ├── instances_refcoco+_train.json
        │   └── instances_refcoco+_val.json
        └── refcocog/
            ├── instances_refcocog_train.json
            └── instances_refcocog_val.json
```

---

## 2. Ref-YouTube-VOS (Stage II & Evaluation)

Download Ref-YouTube-VOS from the [official competition page](https://competitions.codalab.org/competitions/29139#participate-get_data) and organize it as:

```text
GeoLaV/
└── data/
    └── ref-youtube-vos/
        ├── meta_expressions/
        │   ├── train/meta_expressions.json
        │   ├── valid/meta_expressions.json
        │   └── test/meta_expressions.json
        ├── train/
        │   ├── JPEGImages/
        │   ├── Annotations/
        │   └── meta.json
        └── valid/
            └── JPEGImages/
```

---

## 3. Ref-DAVIS17 (Evaluation)

1. Download `DAVIS-2017-Unsupervised-trainval-480p.zip` and `DAVIS-2017_semantics-480p.zip` from [davischallenge.org](https://davischallenge.org/davis2017/code.html).
2. Download the referring text annotations (`davis_text_annotations.zip`) from the [MPI-INF Ref-DAVIS17 page](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/video-segmentation/video-object-segmentation-with-language-referring-expressions).
3. Place the archives in `data/ref-davis/`, unzip them, and convert to Ref-YouTube-VOS format:

```bash
cd data/ref-davis
unzip -o davis_text_annotations.zip
unzip -o DAVIS-2017_semantics-480p.zip
unzip -o DAVIS-2017-Unsupervised-trainval-480p.zip
cd ../..

python tools/data/convert_davis_to_ytvos.py

cd data/ref-davis
unzip -o DAVIS-2017-Unsupervised-trainval-480p.zip
cd ../..
```

---

## 4. MeViS (Stage II & Evaluation)

Download and unzip MeViS from the [official CodaLab competition](https://codalab.lisn.upsaclay.fr/competitions/15094):

```text
GeoLaV/
└── data/
    └── MeViS_release/
        ├── train/
        │   ├── JPEGImages/
        │   ├── mask_dict.json
        │   └── meta_expressions.json
        ├── valid_u/
        │   ├── JPEGImages/
        │   ├── mask_dict.json
        │   └── meta_expressions.json
        └── valid/
            ├── JPEGImages/
            ├── mask_dict.json
            └── meta_expressions.json
```
