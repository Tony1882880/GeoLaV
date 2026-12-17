import torch.utils.data
import torchvision

from .davis import build as build_davis
from .mevis import build as build_mevis
from .refexp import build as build_refexp
from .refexp_novel import build as build_refexp_novel
from .ytvos import build as build_ytvos


def get_coco_api_from_dataset(dataset):
    for _ in range(10):
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
    if isinstance(dataset, torchvision.datasets.CocoDetection):
        return dataset.coco
    return None


def build_dataset(dataset_file: str, image_set: str, args):
    if dataset_file == 'mevis':
        return build_mevis(image_set, args)
    if dataset_file == 'ytvos':
        return build_ytvos(image_set, args)
    if dataset_file == 'davis':
        return build_davis(image_set, args)
    if dataset_file in ('refcoco', 'refcoco+', 'refcocog'):
        return build_refexp(dataset_file, image_set, args)
    if dataset_file in ('refcoco_novel', 'refcoco+_novel', 'refcocog_novel'):
        return build_refexp_novel(dataset_file, image_set, args)
    raise ValueError(f"Dataset '{dataset_file}' is not supported.")
