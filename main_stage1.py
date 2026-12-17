"""
GeoLaV Stage I Training Script: Monocular Geometry Pretraining (MGP)
Paper: Boosting Text-Driven Video Segmentation via Geometry-Aware Distillation (ECCV 2026)

Protocol (Sec. 3.2 & 4.1):
  - Datasets: RefCOCO, RefCOCO+, RefCOCOg augmented with 5 synthesized novel views per image
  - Teacher: Frozen VFM encoder (DINOv3-ViT-L)
  - Schedule: 6 epochs, initial lr = 1e-4 decayed to 2e-5 (lr_drop=[4], lr_gamma=0.2), Adam
"""
import argparse
import copy
import datetime
import json
import os
import random
import sys
import time
from collections import namedtuple
from os.path import join
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import datasets.samplers as samplers
import opts
import util.misc as utils
from datasets import build_dataset, get_coco_api_from_dataset
from datasets.coco_eval import CocoEvaluator
from engine import evaluate, train_one_epoch
from models.geolav import build_geolav
from models.postprocessors import build_postprocessors
from models.geolav_base import strip_distillation_keys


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

    model = build_geolav(args, stage=1)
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

    if args.dataset_file == 'all':
        dataset_names = ["refcoco_novel", "refcoco+_novel", "refcocog_novel"]
    else:
        dataset_names = [args.dataset_file if args.dataset_file.endswith('_novel') else f"{args.dataset_file}_novel"]

    dataset_train = torch.utils.data.ConcatDataset(
        [build_dataset(name, image_set="train", args=args) for name in dataset_names]
    )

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

    ValTuple = namedtuple("ValTuple", ["dataset_name", "dataloader", "base_ds", "evaluator_list"])
    val_tuples = []
    for name in ["refcoco"]:
        dataset_val = build_dataset(name, image_set="val", args=args)
        sampler_val = (
            samplers.DistributedSampler(dataset_val, shuffle=False)
            if args.distributed
            else torch.utils.data.SequentialSampler(dataset_val)
        )
        data_loader_val = DataLoader(
            dataset_val,
            args.batch_size_val,
            sampler=sampler_val,
            drop_last=False,
            collate_fn=utils.collate_fn,
            num_workers=args.num_workers,
        )
        base_ds = get_coco_api_from_dataset(dataset_val)
        val_tuples.append(ValTuple(dataset_name=name, dataloader=data_loader_val, base_ds=base_ds, evaluator_list=None))

    def build_evaluator_list(base_ds):
        return [CocoEvaluator(base_ds, ("segm",), useCats=False)]

    output_dir = Path(args.output_dir)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        raw_sd = strip_distillation_keys(checkpoint['model'], strip_proj=False)
        missing_keys, unexpected_keys = model_without_ddp.load_state_dict(raw_sd, strict=False)
        missing_keys = list(strip_distillation_keys({k: None for k in missing_keys}, strip_proj=False).keys())
        unexpected_keys = [
            k for k in unexpected_keys if not (k.endswith('total_params') or k.endswith('total_ops'))
        ]
        if missing_keys:
            print('Missing Keys:', missing_keys)
        if unexpected_keys:
            print('Unexpected Keys:', unexpected_keys)
        if not missing_keys and not unexpected_keys:
            print("Model weights loaded cleanly.")

        if (
            not args.eval
            and args.resume_optimizer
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

    if args.eval:
        print("Evaluating Stage I model on RefCOCO val...")
        test_stats = {}
        for item in val_tuples:
            item = item._replace(evaluator_list=build_evaluator_list(item.base_ds))
            postprocessors = build_postprocessors()
            curr_stats = evaluate(
                model=model,
                postprocessors=postprocessors,
                data_loader=item.dataloader,
                device=device,
                args=args,
            )
            test_stats.update({f"{item.dataset_name}_{k}": v for k, v in curr_stats.items()})

        log_stats = {**{f"test_{k}": v for k, v in test_stats.items()}}
        print(log_stats)
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
        return

    print("Start GeoLaV Stage I (Monocular Geometry Pretraining)...")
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
            stage=1,
            args=args,
        )
        lr_scheduler.step()

        if args.output_dir:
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

        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            'epoch': epoch,
        }
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"Stage I training finished in {total_time}")


if __name__ == '__main__':
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser('GeoLaV Stage I: Monocular Geometry Pretraining', parents=[opts.get_args_parser()])
    # Stage I defaults matching ECCV 2026 paper Sec. 4.1
    parser.set_defaults(
        dataset_file='all',
        epochs=6,
        lr=1e-4,
        lr_drop=[4],
        lr_gamma=0.2,
        clip_max_norm=0.1,
        num_novel_views=5,
        teacher_3d='none',
        lambda_vfm=0.4,
        lambda_3d=0.0,
    )
    args = parser.parse_args()
    args.output_dir = os.path.join(args.output_dir, args.name_exp)
    main(args)
