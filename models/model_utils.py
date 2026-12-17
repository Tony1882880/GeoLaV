from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor
from models.sam2.modeling.sam2_utils import postprocess_masks


@dataclass
class DecoderOutput:
    """Container for SAM2 mask decoder outputs."""
    ious: Optional[Tensor] = None
    low_res_masks: Optional[Tensor] = None
    high_res_masks: Optional[Tensor] = None
    obj_ptr: Optional[Tensor] = None
    early_obj_ptr: Optional[Tensor] = None
    object_score_logits: Optional[Tensor] = None
    pix_feat_with_mem: Optional[Tensor] = None
    masks: Optional[Tensor] = None
    loss_vfm: Optional[Tensor] = None
    loss_3d: Optional[Tensor] = None

    def compute_mask(self, image_size, original_size):
        assert self.low_res_masks is not None, "Call compute_mask only after setting 'low_res_masks'."
        self.masks = postprocess_masks(
            self.low_res_masks,
            image_size,
            input_size=original_size,
            original_size=original_size,
        )

    def move_to_cpu(self):
        self.low_res_masks = self.low_res_masks.cpu()
        self.high_res_masks = self.high_res_masks.cpu()
        self.obj_ptr = self.obj_ptr.cpu()
        self.object_score_logits = self.object_score_logits.cpu()
        if self.pix_feat_with_mem is not None:
            self.pix_feat_with_mem = self.pix_feat_with_mem.cpu()
        if self.masks is not None:
            self.masks = self.masks.cpu()
        return self


@dataclass
class BackboneOutput:
    """Container for vision-language backbone and optional distillation teacher features."""
    B: int = None
    T: int = None
    orig_size: list = None
    vision_feats: list = None
    vision_pos_embeds: list = None
    feat_sizes: list = None
    state: Optional[Tensor] = None
    motion_state: Optional[Tensor] = None
    feature_vfm: Optional[Tensor] = None
    feature_3d: Optional[Tensor] = None

    def get_current_feats(self, idx):
        return [x[:, idx:idx + 1, :] for x in self.vision_feats]

    def get_current_pos_embeds(self, idx):
        return [x[:, idx:idx + 1, :] for x in self.vision_pos_embeds]

    def get_high_res_features(self, current_vision_feats):
        return [
            x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
            for x, s in zip(current_vision_feats[:-1], self.feat_sizes[:-1])
        ]

    def move_to_cpu(self):
        self.vision_feats = [x.cpu() for x in self.vision_feats]
        self.vision_pos_embeds = [x.cpu() for x in self.vision_pos_embeds]
        return self


def get_same_object_labels(mask_w_mem, mask_no_mem, obj_score_logits):
    """Determine whether memory-conditioned and memory-less predictions refer to different objects."""
    mask_w_mem = mask_w_mem > 0
    mask_no_mem = mask_no_mem > 0
    iou = (mask_w_mem & mask_no_mem).sum() / ((mask_w_mem | mask_no_mem).sum() + 1e-6)
    if iou < 0.1 and obj_score_logits > 0:
        return torch.tensor([1])
    elif iou > 0.7:
        return torch.tensor([0])
    return torch.tensor([-1])
