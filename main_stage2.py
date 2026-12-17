"""
GeoLaV Stage II Training Script: Geometry-Aware Distillation (GAD)
Paper: Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation (ECCV 2026)

Protocol (Sec. 3.3 & 4.1):
  - Initialized from Stage I pretrained weights (--resume)
  - Teachers: Frozen 3D-aware encoder (Pi3, optional VGGT) + Frozen VFM encoder (DINOv3-ViT-L)
  - Ref-YouTube-VOS: 4 epochs, lr = 2e-6 (evaluated on Ref-YouTube-VOS & Ref-DAVIS17)
  - MeViS: 2 epochs, lr = 2e-6 (evaluated on MeViS)
  - Optimizer: Adam on 4x NVIDIA A100 GPUs
"""
import argparse
import copy
import datetime
import json
import os
import random
import sys
import time
from os.path import join
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import datasets.samplers as samplers
import opts
import util.misc as utils
from datasets import build_dataset
from engine import train_one_epoch
from models.geolav import build_geolav
from models.geolav_base import strip_distillation_keys
from util.misc import on_load_checkpoint


def main(args):
    utils.init_distributed_mode(args)
    if args.output_dir and utils.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        args.log_file = join(args.output_dir, 'log.txt')
        with open(args.log_file, 'w') as fp:
            fp.writelines(" ".join(sys.argv) + '\n')
            fp.writelines(str(args.__dict__) + '\n\n')

    print(args)
    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = build_geolav(args, stage=2)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    n_parameters_tot = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model_without_ddp.parameters() if p.requires_grad]
    fixed_params = [p for p in model_without_ddp.parameters() if not p.requires_grad]
    print(f"Total params (incl. frozen teachers): {n_parameters_tot:,}")
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")
    print(f"Fixed params: {sum(p.numel() for p in fixed_params):,}")

    param_list = [{'params': trainable_params, 'initial_lr': args.lr}]
    optimizer = torch.optim.AdamW(param_list, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.lr_drop, gamma=args.lr_gamma
    )

    dataset_train = build_dataset(args.dataset_file, image_set="train", args=args)

    per_gpu_batch_size = max(1, int(args.batch_size / args.ngpu))
    if args.distributed:
        sampler_train = samplers.DistributedSampler(dataset_train)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    batch_sampler_train = torch.utils.data.BatchSampler(sampler_train, per_gpu_batch_size, drop_last=True)
    data_loader_train = DataLoader(
        dataset_train,
        batch_sampler=batch_sampler_train,
        collate_fn=utils.collate_fn,
        num_workers=args.num_workers,
    )

    output_dir = Path(args.output_dir)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        checkpoint['model'] = strip_distillation_keys(checkpoint['model'], strip_proj=False)
        checkpoint = on_load_checkpoint(model_without_ddp, checkpoint)
        missing_keys, unexpected_keys = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        missing_keys = list(strip_distillation_keys({k: None for k in missing_keys}, strip_proj=False).keys())
        unexpected_keys = [
            k for k in unexpected_keys if not (k.endswith('total_params') or k.endswith('total_ops'))
        ]
        if missing_keys:
            print('Missing Keys:', missing_keys)
        if unexpected_keys:
            print('Unexpected Keys:', unexpected_keys)

        if (
            args.resume_optimizer
            and 'optimizer' in checkpoint
            and 'lr_scheduler' in checkpoint
            and 'epoch' in checkpoint
        ):
            p_groups = copy.deepcopy(optimizer.param_groups)
            optimizer.load_state_dict(checkpoint['optimizer'])
            for pg, pg_old in zip(optimizer.param_groups, p_groups):
                pg['lr'] = pg_old['lr']
                pg['initial_lr'] = pg_old['initial_lr']
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1

    if args.motion_prompt:
        mlp_weights = model_without_ddp.sam.sam_prompt_encoder.project_text.state_dict()
        model_without_ddp.sam.sam_prompt_encoder.project_motion_prompts.load_state_dict(mlp_weights)

    print("Start GeoLaV Stage II (Geometry-Aware Distillation)...")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            sampler_train.set_epoch(epoch)

        train_stats = train_one_epoch(
            model=model,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            max_norm=args.clip_max_norm,
            stage=2,
            args=args,
        )
        lr_scheduler.step()

        if args.output_dir:
            # Filter out frozen teachers; inference scripts automatically ignore training-only proj heads
            filtered_sd = strip_distillation_keys(model_without_ddp.state_dict(), strip_proj=False)
            for ckpt_path in [output_dir / 'checkpoint.pth', output_dir / f'checkpoint{epoch:04d}.pth']:
                utils.save_on_master(
                    {
                        'model': filtered_sd,
                        'optimizer': optimizer.state_dict(),
                        'lr_scheduler': lr_scheduler.state_dict(),
                        'epoch': epoch,
                        'args': args,
                    },
                    ckpt_path,
                )

            # Also save a lightweight inference-only checkpoint (exact 202M base params, zero proj heads)
            inference_sd = strip_distillation_keys(model_without_ddp.state_dict(), strip_proj=True)
            utils.save_on_master({'model': inference_sd, 'epoch': epoch}, output_dir / 'model_inference.pth')

        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            'epoch': epoch,
        }
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"Stage II training finished in {total_time}")


if __name__ == '__main__':
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser('GeoLaV Stage II: Geometry-Aware Distillation', parents=[opts.get_args_parser()])
    # Stage II defaults matching ECCV 2026 paper Sec. 4.1
    parser.set_defaults(
        dataset_file='ytvos',
        epochs=4,
        lr=2e-6,
        lr_drop=[100],
        lr_gamma=0.1,
        clip_max_norm=1.0,
        num_frames=6,
        teacher_3d='pi3',
        lambda_vfm=0.2,
        lambda_3d=0.2,
    )
    args = parser.parse_args()
    args.output_dir = os.path.join(args.output_dir, args.name_exp)
    main(args)
