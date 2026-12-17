"""
GeoLaV: Geometry-enhanced Language-guided Video segmentation (ECCV 2026)

Implements both:
  - Stage I: Monocular Geometry Pretraining (MGP) with synthesized novel-view pseudo-videos
             and frozen VFM (DINOv3-ViT-L) feature alignment (Sec. 3.2, Eqs. 4, 7, 8).
  - Stage II: Geometry-Aware Distillation (GAD) on real RVOS videos with dual frozen teachers:
             3D-aware encoder (Pi3 / optional VGGT) + VFM encoder (DINOv3-ViT-L) (Sec. 3.3, Eqs. 9, 10).

Projection heads and teacher encoders are used only during training and introduce zero
additional parameters or compute at inference (see models/geolav_base.py).
"""
import math
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.model_utils import BackboneOutput, DecoderOutput, get_same_object_labels
from models.geolav_base import GeoLaVBase, build_base_components


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_projection_head(in_dim: int, out_dim: int) -> nn.Sequential:
    """Two-layer MLP with GELU activation (Paper Eqs. 7 & 9)."""
    return nn.Sequential(
        nn.Linear(in_dim, in_dim * 2),
        nn.GELU(),
        nn.Linear(in_dim * 2, out_dim),
    )


class GeoLaV(GeoLaVBase):
    def __init__(
        self,
        image_encoder_embed_dim,
        text_encoder,
        text_encoder_embed_dim,
        fusion_stages_txt,
        fusion_stages,
        image_size,
        sam,
        conditional_memory_encoder,
        adapter_dim,
        args,
        stage: int = 1,
        encoder_vfm: Optional[nn.Module] = None,
        vfm_dim: Optional[int] = None,
        encoder_3d: Optional[nn.Module] = None,
        teacher_3d_type: str = 'none',
        teacher_3d_dim: Optional[int] = None,
    ):
        super().__init__(
            image_encoder_embed_dim=image_encoder_embed_dim,
            text_encoder=text_encoder,
            text_encoder_embed_dim=text_encoder_embed_dim,
            fusion_stages_txt=fusion_stages_txt,
            fusion_stages=fusion_stages,
            image_size=image_size,
            sam=sam,
            conditional_memory_encoder=conditional_memory_encoder,
            adapter_dim=adapter_dim,
            args=args,
        )

        assert stage in (1, 2), f"stage must be 1 or 2, got {stage}"
        self.stage = stage
        self.vfm_image_size = getattr(args, 'vfm_image_size', 1024)
        self.teacher_3d_type = teacher_3d_type
        self.teacher_3d_image_size = getattr(args, 'teacher_3d_image_size', 896)
        self.pi3_feat_type = getattr(args, 'pi3_feat_type', 'encoder')
        self.save_feat_vis_dir = getattr(args, 'save_feat_vis_dir', None)

        # Frozen VFM teacher (e.g., DINOv3-ViT-L) + trainable projection head
        self.encoder_vfm = encoder_vfm
        self.proj_vfm = build_projection_head(adapter_dim, vfm_dim) if encoder_vfm is not None else None

        # Frozen 3D-aware teacher (e.g., Pi3 / VGGT) + trainable projection head
        self.encoder_3d = encoder_3d
        self.proj_3d = build_projection_head(adapter_dim, teacher_3d_dim) if encoder_3d is not None else None

        self.register_buffer(
            "_imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True):
        """Keep frozen teacher encoders in eval mode even during training."""
        super().train(mode)
        if self.encoder_vfm is not None:
            self.encoder_vfm.eval()
        if self.encoder_3d is not None:
            self.encoder_3d.eval()
        return self

    @torch.no_grad()
    def _extract_vfm_features(self, samples: Tensor, B: int, T: int) -> Tensor:
        """
        Extract patch tokens from the frozen VFM teacher (DINOv3-ViT-L).
        Input `samples` is [B*T, 3, H, W] already ImageNet-normalized.
        Returns tensor of shape [B, T, N_patches, D_vfm].
        """
        x = samples
        if x.shape[-2:] != (self.vfm_image_size, self.vfm_image_size):
            x = F.interpolate(
                x,
                size=(self.vfm_image_size, self.vfm_image_size),
                mode="bilinear",
                align_corners=False,
            )
        outputs = self.encoder_vfm(pixel_values=x)
        hs = outputs.last_hidden_state  # [B*T, 1 + R + N, D]
        num_reg = getattr(self.encoder_vfm.config, "num_register_tokens", 0)
        patch_tokens = hs[:, 1 + num_reg:, :].detach()
        return patch_tokens.view(B, T, patch_tokens.shape[1], patch_tokens.shape[2])

    @torch.no_grad()
    def _extract_3d_features(self, samples: Tensor, B: int, T: int) -> Tensor:
        """
        Extract geometry-aware patch tokens from the frozen 3D teacher (Pi3 or VGGT).
        Input `samples` is [B*T, 3, H, W] already ImageNet-normalized.
        Returns tensor of shape [B, T, N_patches, D_3d].
        """
        target_hw = (self.teacher_3d_image_size, self.teacher_3d_image_size)
        if self.teacher_3d_type == 'pi3':
            x = samples
            if x.shape[-2:] != target_hw:
                x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)

            if self.pi3_feat_type == 'decoder':
                hidden = self.encoder_3d.encoder(x, is_training=True)
                if isinstance(hidden, dict):
                    hidden = hidden["x_norm_patchtokens"]
                decoded, _ = self.encoder_3d.decode(hidden, T, target_hw[0], target_hw[1])
                patch_start = getattr(self.encoder_3d, "patch_start_idx", 5)
                tokens = decoded[:, patch_start:, :].detach()
                return tokens.view(B, T, tokens.shape[1], tokens.shape[2])
            else:
                hidden = self.encoder_3d(x, is_training=True)
                if isinstance(hidden, dict):
                    hidden = hidden["x_norm_patchtokens"]
                tokens = hidden.detach()
                return tokens.view(B, T, tokens.shape[1], tokens.shape[2])

        elif self.teacher_3d_type == 'vggt':
            # VGGT expects images in [0, 1] of shape [B, T, 3, H, W]
            x = (samples * self._imagenet_std + self._imagenet_mean).clamp(0.0, 1.0)
            if x.shape[-2:] != target_hw:
                x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
            x = x.view(B, T, 3, target_hw[0], target_hw[1])
            aggregated_tokens_list, ps_idx = self.encoder_3d(x)
            tokens = aggregated_tokens_list[-1][:, :, ps_idx:, :].detach()
            return tokens

        raise ValueError(f"Unsupported 3D teacher type: {self.teacher_3d_type}")

    def compute_backbone_output(self, samples, captions) -> BackboneOutput:
        samples, BT, orig_size = self.preprocess_visual_features(samples, self.image_size)
        txt, attention_mask, input_ids = self.preprocess_text_features(captions, samples.device)
        B, T = BT

        feature_vfm = None
        feature_3d = None
        if self.training:
            if self.encoder_vfm is not None:
                feature_vfm = self._extract_vfm_features(samples, B, T)
            if self.encoder_3d is not None:
                feature_3d = self._extract_3d_features(samples, B, T)

        if self.motion_prompt:
            vis_outs, state, txt = self._early_fusion_stage(T, samples, txt, attention_mask)
            motion_prompts = self.extract_motion_prompts(captions, input_ids)
            motion_state = [txt_i[motion_prompts[i].bool()] for i, txt_i in enumerate(txt)]
            motion_state = torch.cat(motion_state).repeat_interleave(T, 0)
        else:
            vis_outs, state = self._early_fusion_stage(T, samples, txt, attention_mask)
            motion_state = torch.empty(1, device=samples.device)

        backbone_out = self._forward_fpn(vis_outs)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.sam._prepare_backbone_features(backbone_out)
        return BackboneOutput(
            B=B,
            T=T,
            orig_size=orig_size,
            vision_feats=vision_feats,
            vision_pos_embeds=vision_pos_embeds,
            feat_sizes=feat_sizes,
            state=state,
            motion_state=motion_state,
            feature_vfm=feature_vfm,
            feature_3d=feature_3d,
        )

    def forward(self, samples, captions, targets):
        backbone_output: BackboneOutput = self.compute_backbone_output(samples, captions)
        B, T = backbone_output.B, backbone_output.T

        outputs = {"masks": []}

        for video_record in range(B):
            if self.training or T == 1:
                self.memory_bank, self.last_frame_cme_applied = {}, 0
            elif targets[0]['frame_ids'][0] == 0:
                self.memory_bank, self.last_frame_cme_applied = {}, 0

            for frame_idx in range(T):
                idx = video_record * T + frame_idx
                if self.training or T == 1:
                    memory_idx = frame_idx
                else:
                    memory_idx = targets[0]['frame_ids'][frame_idx]

                current_vision_feats = backbone_output.get_current_feats(idx)
                decoder_out_w_mem: DecoderOutput = self.compute_decoder_out_w_mem(
                    backbone_output, idx, memory_idx, self.memory_bank
                )

                # Compute cosine similarity distillation losses on memory-attention features (Eqs. 8 & 10)
                if self.training:
                    if self.proj_vfm is not None and backbone_output.feature_vfm is not None:
                        loss_vfm = self.feature_similarity_loss(
                            decoder_out_w_mem.pix_feat_with_mem,
                            backbone_output.feature_vfm[video_record, frame_idx],
                            self.proj_vfm,
                            save_vis_dir=os.path.join(self.save_feat_vis_dir, "vfm") if self.save_feat_vis_dir else None,
                            save_prefix="vfm",
                        )
                        outputs.setdefault("loss_vfm", []).append(loss_vfm)

                    if self.proj_3d is not None and backbone_output.feature_3d is not None:
                        loss_3d = self.feature_similarity_loss(
                            decoder_out_w_mem.pix_feat_with_mem,
                            backbone_output.feature_3d[video_record, frame_idx],
                            self.proj_3d,
                            save_vis_dir=os.path.join(self.save_feat_vis_dir, "3d") if self.save_feat_vis_dir else None,
                            save_prefix="geo3d",
                        )
                        outputs.setdefault("loss_3d", []).append(loss_3d)

                if self.use_cme_head:
                    if (
                        memory_idx - self.last_frame_cme_applied >= self.cme_decision_window - 1
                        and memory_idx > self.cme_decision_window
                    ):
                        decoder_out_no_mem_cme: DecoderOutput = self.compute_decoder_out_no_mem(backbone_output, idx)
                        pred_cme_logits = self.conditional_memory_encoder(
                            decoder_out_w_mem.obj_ptr.detach(),
                            decoder_out_no_mem_cme.early_obj_ptr.detach(),
                        )

                        if pred_cme_logits.argmax().item() == 1 and not self.training:
                            decoder_out_w_mem = self.apply_decision(decoder_out_w_mem, decoder_out_no_mem_cme)
                            self.last_frame_cme_applied = memory_idx

                        if self.training:
                            cme_label = get_same_object_labels(
                                decoder_out_w_mem.masks.detach().cpu(),
                                decoder_out_no_mem_cme.masks.detach().cpu(),
                                decoder_out_no_mem_cme.object_score_logits.detach(),
                            ).item()
                            outputs.setdefault("pred_cme_logits", []).append(pred_cme_logits)
                            outputs.setdefault("cme_label", []).append(cme_label)

                mem_dict_w_mem = self.compute_memory_bank_dict(
                    decoder_out_w_mem, current_vision_feats, backbone_output.feat_sizes
                )
                self.memory_bank[memory_idx] = mem_dict_w_mem

                # Stage I: ground-truth referring mask exists for the original image (frame_idx == 0);
                # synthesized novel views (frame_idx > 0) are supervised via geometry-consistent feature alignment.
                # Stage II: real video frames all have mask supervision.
                if self.stage == 2 or not self.training or frame_idx == 0:
                    outputs["masks"].append(decoder_out_w_mem.masks)

        masks = torch.cat(outputs["masks"])
        if self.training:
            return outputs
        return {"pred_masks": masks.squeeze(1)}

    def feature_similarity_loss(
        self,
        pix_feat_with_mem: Tensor,
        teacher_feat: Tensor,
        projector: nn.Module,
        save_vis_dir: Optional[str] = None,
        save_prefix: str = "featpair",
    ) -> Tensor:
        """
        Cosine similarity distillation loss between projected memory-attention features
        and frozen teacher features (Paper Eqs. 8 & 10):
            L_sim = 1 - CosSim(P_theta(F_mem), F_teacher)

        Args:
            pix_feat_with_mem: [B, C, H, W] (typically [1, 256, 64, 64])
            teacher_feat: [L, D] or [B, L, D]
            projector: two-layer MLP with GELU activation
        """
        B, _, H, W = pix_feat_with_mem.shape
        device = pix_feat_with_mem.device
        dtype = pix_feat_with_mem.dtype

        if teacher_feat.ndim == 2:
            teacher_feat = teacher_feat.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        elif teacher_feat.ndim == 3:
            teacher_feat = teacher_feat.to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Expected teacher_feat with 2 or 3 dims, got {teacher_feat.ndim}")

        L, D = teacher_feat.shape[1], teacher_feat.shape[2]
        Ht, Wt = self.closest_factor_pair(L)
        teacher_map = teacher_feat.contiguous().view(B, Ht, Wt, D).permute(0, 3, 1, 2)  # [B, D, Ht, Wt]
        if (Ht, Wt) != (H, W):
            teacher_map = F.interpolate(teacher_map, size=(H, W), mode="bilinear", align_corners=False)
        teacher_flat = teacher_map.flatten(2).transpose(1, 2).contiguous().view(B * H * W, D)

        # Project student memory-attention features to teacher embedding space
        student_tokens = pix_feat_with_mem.flatten(2).transpose(1, 2).contiguous()  # [B, H*W, C]
        proj_flat = projector(student_tokens).contiguous().view(B * H * W, D)

        # Cosine similarity loss (Eq. 8 & Eq. 10)
        proj_norm = F.normalize(proj_flat, p=2, dim=-1, eps=1e-6)
        teacher_norm = F.normalize(teacher_flat.detach(), p=2, dim=-1, eps=1e-6)
        cos_sim = (proj_norm * teacher_norm).sum(dim=-1)
        loss = (1.0 - cos_sim).mean()

        if save_vis_dir is not None:
            self._save_pca_vis(
                proj_norm.detach().view(B, H * W, D),
                teacher_norm.detach().view(B, H * W, D),
                B, H, W,
                save_dir=save_vis_dir,
                prefix=save_prefix,
            )

        return loss

    @torch.no_grad()
    def _save_pca_vis(
        self,
        proj_hw: Tensor,
        teacher_hw: Tensor,
        B: int,
        H: int,
        W: int,
        save_dir: str,
        prefix: str = "featpair",
    ):
        rank = self._get_rank()
        if rank != 0:
            return
        os.makedirs(save_dir, exist_ok=True)
        step = self._next_vis_step()
        proj_rgb = self._pca_to_rgb(proj_hw, B, H, W)
        teacher_rgb = self._pca_to_rgb(teacher_hw, B, H, W)

        from PIL import Image
        for b in range(B):
            cat = torch.cat([proj_rgb[b], teacher_rgb[b]], dim=2)  # [3, H, 2W]
            img = Image.fromarray(cat.permute(1, 2, 0).cpu().numpy())
            img.save(os.path.join(save_dir, f"{prefix}_step{step:06d}_b{b:02d}.png"))

    @staticmethod
    @torch.no_grad()
    def _pca_to_rgb(feats: Tensor, B: int, H: int, W: int) -> Tensor:
        D = feats.shape[-1]
        X = feats.reshape(B * H * W, D).float()
        X_mean = X.mean(0, keepdim=True)
        _, _, V = torch.pca_lowrank(X - X_mean, q=3, center=False)
        out = []
        for b in range(B):
            Z = (feats[b].float() - X_mean) @ V[:, :3]
            Z = (Z - Z.mean(0, keepdim=True)) / (Z.std(0, keepdim=True) + 1e-6)
            Z = (Z * 0.5 + 0.5).clamp(0, 1)
            Z = (Z * 255.0).round().to(torch.uint8)
            out.append(Z.view(H, W, 3).permute(2, 0, 1).contiguous())
        return torch.stack(out, dim=0)

    @staticmethod
    def _get_rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return int(os.environ.get("RANK", "0"))

    def _next_vis_step(self) -> int:
        self._featvis_step = getattr(self, "_featvis_step", 0) + 1
        return self._featvis_step

    @staticmethod
    def closest_factor_pair(L: int) -> Tuple[int, int]:
        root = int(math.isqrt(L))
        for h in range(root, 0, -1):
            if L % h == 0:
                return h, L // h
        return 1, L


def _load_vfm_teacher(vfm_teacher_name: str) -> Tuple[Optional[nn.Module], Optional[int]]:
    if not vfm_teacher_name or vfm_teacher_name.lower() == 'none':
        return None, None
    from transformers import AutoModel

    print(f"[GeoLaV] Loading frozen VFM teacher: {vfm_teacher_name}")
    encoder_vfm = AutoModel.from_pretrained(vfm_teacher_name)
    encoder_vfm.eval()
    for p in encoder_vfm.parameters():
        p.requires_grad = False
    vfm_dim = getattr(encoder_vfm.config, "hidden_size", 1024)
    return encoder_vfm, vfm_dim


def _load_3d_teacher(teacher_3d: str, teacher_3d_path: str, pi3_feat_type: str) -> Tuple[Optional[nn.Module], Optional[int]]:
    if not teacher_3d or teacher_3d.lower() == 'none':
        return None, None

    if teacher_3d == 'pi3':
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tp_pi3 = os.path.join(repo_root, "third_party", "Pi3")
        if os.path.isdir(tp_pi3) and tp_pi3 not in sys.path:
            sys.path.insert(0, tp_pi3)
        try:
            from pi3.models.pi3 import Pi3
        except ImportError as exc:
            raise ImportError(
                "Pi3 is required for `--teacher_3d pi3`. Please install Pi3 following docs/INSTALL.md "
                "(https://github.com/yyfz/Pi3)."
            ) from exc

        repo_or_path = teacher_3d_path or "yyfz233/Pi3"
        print(f"[GeoLaV] Loading frozen Pi3 teacher ({pi3_feat_type} features): {repo_or_path}")
        pi3_model = Pi3.from_pretrained(repo_or_path)
        if pi3_feat_type == 'decoder':
            encoder_3d = pi3_model
            dim_3d = pi3_model.dec_embed_dim * 2  # 2048
        else:
            encoder_3d = pi3_model.encoder
            dim_3d = pi3_model.encoder.blocks[0].attn.qkv.in_features  # 1024

        encoder_3d.eval()
        for p in encoder_3d.parameters():
            p.requires_grad = False
        return encoder_3d, dim_3d

    if teacher_3d == 'vggt':
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tp_vggt = os.path.join(repo_root, "third_party", "vggt")
        if os.path.isdir(tp_vggt) and tp_vggt not in sys.path:
            sys.path.insert(0, tp_vggt)
        try:
            from vggt.models.vggt import VGGT
        except ImportError as exc:
            raise ImportError(
                "VGGT is required for `--teacher_3d vggt`. Please install VGGT following docs/INSTALL.md "
                "(https://github.com/facebookresearch/vggt)."
            ) from exc

        repo_or_path = teacher_3d_path or "facebook/VGGT-1B"
        print(f"[GeoLaV] Loading frozen VGGT teacher: {repo_or_path}")
        vggt_model = VGGT.from_pretrained(repo_or_path)
        encoder_3d = vggt_model.aggregator
        dim_3d = 2048
        encoder_3d.eval()
        for p in encoder_3d.parameters():
            p.requires_grad = False
        return encoder_3d, dim_3d

    raise ValueError(f"Unsupported --teacher_3d value: {teacher_3d}")


def build_geolav(args, stage: int = 1) -> GeoLaV:
    """
    Build the GeoLaV model for Stage I (Monocular Geometry Pretraining)
    or Stage II (Geometry-Aware Distillation).
    """
    sam, sam_embed_dim, roberta, text_encoder_embed_dim, cme = build_base_components(args)

    encoder_vfm, vfm_dim = _load_vfm_teacher(args.vfm_teacher)
    encoder_3d, teacher_3d_dim = _load_3d_teacher(args.teacher_3d, args.teacher_3d_path, args.pi3_feat_type)

    model = GeoLaV(
        image_encoder_embed_dim=sam_embed_dim,
        text_encoder=roberta,
        text_encoder_embed_dim=text_encoder_embed_dim,
        fusion_stages_txt=args.fusion_stages_txt,
        fusion_stages=args.fusion_stages,
        image_size=sam.image_size,
        sam=sam,
        conditional_memory_encoder=cme,
        adapter_dim=args.adapter_dim,
        args=args,
        stage=stage,
        encoder_vfm=encoder_vfm,
        vfm_dim=vfm_dim,
        encoder_3d=encoder_3d,
        teacher_3d_type=args.teacher_3d,
        teacher_3d_dim=teacher_3d_dim,
    )

    # Freeze backbone encoders and teachers; train adapters, CME, text prompt projection, and distillation heads
    trainable_keywords = (
        'adapter',
        'conditional_memory_encoder',
        'project_text',
        'project_motion_prompts',
        'proj_vfm',
        'proj_3d',
    )
    for param_name, param in model.named_parameters():
        if not any(kw in param_name for kw in trainable_keywords):
            param.requires_grad = False

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return model
