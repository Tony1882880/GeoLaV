"""
Unified training and evaluation engine for GeoLaV (Stage I & Stage II).
"""
import math
import os
import sys
from typing import Iterable

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.nn import functional as F

import util.misc as utils
from models.segmentation import loss_masks
from tools.metrics import calculate_precision_at_k_and_iou_metrics


def _mean_loss(losses):
    if torch.is_tensor(losses):
        return losses
    tensor_list = [t for t in losses if torch.is_tensor(t)]
    assert len(tensor_list) > 0, "Expected at least one tensor in distillation loss list."
    return torch.stack([t.float() for t in tensor_list]).mean()


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_norm: float = 0.0,
    stage: int = 1,
    args=None,
):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 10

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        model.train()
        samples = samples.to(device)
        captions = [t["caption"] for t in targets]
        outputs = model(samples, captions, targets)

        losses = {}
        # Stage I supervises segmentation on frame 0 (original COCO image); Stage II on all video frames
        seg_num_frames = 1 if stage == 1 else samples.tensors.shape[1]
        seg_loss = loss_masks(torch.cat(outputs["masks"]), targets, num_frames=seg_num_frames)
        losses.update(seg_loss)

        if args.use_cme_head and "pred_cme_logits" in outputs and len(outputs["pred_cme_logits"]) > 0:
            weight = torch.tensor([1.0, 2.0], device=device)
            cme_loss = F.cross_entropy(
                torch.cat(outputs["pred_cme_logits"]),
                target=torch.tensor(outputs["cme_label"], dtype=torch.long, device=device),
                ignore_index=-1,
                weight=weight,
            )
            losses["CME_loss"] = cme_loss if not torch.isnan(cme_loss) else torch.tensor(0.0, device=device)

        if "loss_vfm" in outputs and len(outputs["loss_vfm"]) > 0 and args.lambda_vfm > 0:
            losses["loss_vfm"] = args.lambda_vfm * _mean_loss(outputs["loss_vfm"])

        if "loss_3d" in outputs and len(outputs["loss_3d"]) > 0 and args.lambda_3d > 0:
            losses["loss_3d"] = args.lambda_3d * _mean_loss(outputs["loss_3d"])

        loss_dict = losses
        total_loss = sum(loss_dict.values())

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v for k, v in loss_dict_reduced.items()}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())
        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        total_loss.backward()

        if max_norm > 0:
            grad_total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        else:
            grad_total_norm = utils.get_total_grad_norm(model.parameters(), max_norm)

        optimizer.step()

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(grad_norm=grad_total_norm)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    postprocessors,
    data_loader,
    device: torch.device,
    args,
):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    predictions = []
    dataset_name = None

    for samples, targets in metric_logger.log_every(data_loader, 20, header):
        dataset_name = targets[0]["dataset_name"]
        samples = samples.to(device)
        captions = [t["caption"] for t in targets]
        targets = utils.targets_to(targets, device)

        outputs = model(samples, captions, targets)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        results = postprocessors['segm']([], outputs, orig_target_sizes, target_sizes)

        for p, target in zip(results, targets):
            for m in p['rle_masks']:
                predictions.append({
                    'image_id': target['image_id'].item(),
                    'category_id': 1,
                    'segmentation': m,
                    'score': 1.0,
                })

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    gathered_pred_lists = utils.all_gather(predictions)
    predictions = [p for p_list in gathered_pred_lists for p in p_list]

    eval_metrics = {}
    if utils.is_main_process():
        if dataset_name == 'refcoco':
            coco_gt = COCO(os.path.join(args.coco_path, 'refcoco/instances_refcoco_val.json'))
        elif dataset_name == 'refcoco+':
            coco_gt = COCO(os.path.join(args.coco_path, 'refcoco+/instances_refcoco+_val.json'))
        elif dataset_name == 'refcocog':
            coco_gt = COCO(os.path.join(args.coco_path, 'refcocog/instances_refcocog_val.json'))
        else:
            raise NotImplementedError(f"Unsupported evaluation dataset: {dataset_name}")

        coco_pred = coco_gt.loadRes(predictions)
        coco_eval = COCOeval(coco_gt, coco_pred, iouType='segm')
        coco_eval.params.useCats = 0
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        ap_labels = ['mAP 0.5:0.95', 'AP 0.5', 'AP 0.75', 'AP 0.5:0.95 S', 'AP 0.5:0.95 M', 'AP 0.5:0.95 L']
        eval_metrics = {label: float(val) for label, val in zip(ap_labels, coco_eval.stats[:6])}
        precision_at_k, overall_iou, mean_iou = calculate_precision_at_k_and_iou_metrics(coco_gt, coco_pred)
        eval_metrics.update({f'segm P@{k}': float(m) for k, m in zip([0.5, 0.6, 0.7, 0.8, 0.9], precision_at_k)})
        eval_metrics.update({'segm overall_iou': float(overall_iou), 'segm mean_iou': float(mean_iou)})
        print(eval_metrics)

    return eval_metrics
