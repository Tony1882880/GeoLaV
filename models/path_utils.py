import os
import sys
import tarfile
import py3_wget


SAM2_WEIGHTS_URL = {
    'tiny': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt',
    'base': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt',
    'large': 'https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt',
}
SAM2_PATHS_CONFIG = {
    'tiny': ('pretrain/sam2_hiera_tiny.pt', 'sam2_configs/sam2_hiera_t.yaml'),
    'base': ('pretrain/sam2_hiera_base_plus.pt', 'sam2_configs/sam2_hiera_b+.yaml'),
    'large': ('pretrain/sam2_hiera_large.pt', 'sam2_configs/sam2_hiera_l.yaml'),
}

ROBERTA_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/fairseq/models/roberta.base.tar.gz'
ROBERTA_WEIGHTS_PATH = 'pretrain/roberta.base'


def ensure_parent_dir(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def get_roberta_weights():
    ensure_parent_dir(ROBERTA_WEIGHTS_PATH)
    archive_path = ROBERTA_WEIGHTS_PATH + '.tar.gz'
    print("Downloading RoBERTa-base weights...")
    py3_wget.download_file(ROBERTA_WEIGHTS_URL, archive_path)
    print("Extracting RoBERTa-base weights...")
    try:
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(path=os.path.dirname(ROBERTA_WEIGHTS_PATH))
    except Exception as exc:
        print(f"Failed to extract RoBERTa weights: {exc}")
        sys.exit(1)
