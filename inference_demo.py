"""
Demo inference script for GeoLaV on custom videos, frame folders, or images.
"""
import argparse
import os
import random
import sys
import time
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

import opts
from datasets.transform_utils import VideoEvalDataset, vis_add_mask
from models.geolav_base import build_geolav_inference, strip_distillation_keys
from tools.colormap import colormap
from util.misc import on_load_checkpoint

color_list = colormap().astype('uint8').tolist()


def main(args):
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    input_path = args.input_path
    save_path_prefix = args.output_dir
    os.makedirs(save_path_prefix, exist_ok=True)

    start_time = time.time()
    model = build_geolav_inference(args)
    device = torch.device(args.device)
    model.to(device)

    checkpoint = torch.load(args.resume, map_location='cpu')
    checkpoint['model'] = strip_distillation_keys(checkpoint['model'], strip_proj=True)
    checkpoint = on_load_checkpoint(model, checkpoint)
    model.load_state_dict(checkpoint['model'], strict=False)

    print('Start GeoLaV demo inference...')
    inference(args, model, save_path_prefix, input_path, args.text_prompts)

    print(f"Total inference time: {time.time() - start_time:.4f} s")


def extract_frames_from_mp4(video_path):
    extract_folder = 'frames_' + os.path.splitext(os.path.basename(video_path))[0]
    print(f'Extracting frames from .mp4 into {extract_folder} with ffmpeg...')
    if os.path.isdir(extract_folder):
        print(f'{extract_folder} already exists, reusing extracted frames.')
    else:
        os.makedirs(extract_folder)
        cmd = f'ffmpeg -i "{video_path}" -loglevel error -vf fps=10 "{extract_folder}/frame_%05d.png"'
        ret = os.system(cmd)
        if ret != 0:
            print('Failed to extract frames with ffmpeg.')
            sys.exit(ret)
    frames_list = sorted([os.path.splitext(frame)[0] for frame in os.listdir(extract_folder)])
    return extract_folder, frames_list, '.png'


def compute_masks(args, model, text_prompt, frames_folder, frames_list, ext):
    all_pred_masks = []
    vd = VideoEvalDataset(frames_folder, frames_list, ext=ext)
    dl = DataLoader(vd, batch_size=args.eval_clip_window, num_workers=args.num_workers, shuffle=False)
    origin_w, origin_h = vd.origin_w, vd.origin_h

    for imgs, clip_frames_ids in tqdm(dl):
        clip_frames_ids = clip_frames_ids.tolist()
        imgs = imgs.to(args.device)
        img_h, img_w = imgs.shape[-2:]
        size = torch.as_tensor([int(img_h), int(img_w)], device=args.device)
        target = {"size": size, 'frame_ids': clip_frames_ids}

        with torch.no_grad():
            outputs = model([imgs], [text_prompt], [target])

        pred_masks = outputs["pred_masks"].unsqueeze(0)
        pred_masks = F.interpolate(pred_masks, size=(origin_h, origin_w), mode='bilinear', align_corners=False)
        pred_masks = (pred_masks.sigmoid() > args.threshold)[0].cpu()
        all_pred_masks.append(pred_masks)

    return torch.cat(all_pred_masks, dim=0).numpy()


def inference(args, model, save_path_prefix, in_path, text_prompts):
    if os.path.isfile(in_path) and not args.image_level:
        frames_folder, frames_list, ext = extract_frames_from_mp4(in_path)
    elif os.path.isfile(in_path) and args.image_level:
        fname, ext = os.path.splitext(in_path)
        frames_list = [os.path.basename(fname)]
        frames_folder = os.path.dirname(in_path)
    else:
        frames_folder = in_path
        all_files = sorted(os.listdir(frames_folder))
        ext = os.path.splitext(all_files[0])[1]
        frames_list = [os.path.splitext(f)[0] for f in all_files if os.path.splitext(f)[1] == ext]

    model.eval()
    print(f'Running inference on {len(frames_list)} frame(s)...')
    for i, text_prompt in enumerate(text_prompts):
        all_pred_masks = compute_masks(args, model, text_prompt, frames_folder, frames_list, ext)
        safe_prompt = text_prompt.replace(' ', '_').replace('/', '_')
        save_vis_dir = join(save_path_prefix, safe_prompt)
        os.makedirs(save_vis_dir, exist_ok=True)
        print(f'Saving visualizations to {save_vis_dir}')

        out_files = []
        for t, frame in enumerate(frames_list):
            img_path = join(frames_folder, frame + ext)
            source_img = Image.open(img_path).convert('RGBA')
            source_img = vis_add_mask(source_img, all_pred_masks[t], color_list[i % len(color_list)])
            save_path = join(save_vis_dir, frame + '.png')
            source_img.save(save_path)
            out_files.append(save_path)

        if not args.image_level:
            from moviepy import ImageSequenceClip
            clip = ImageSequenceClip(out_files, fps=10)
            clip.write_videofile(join(save_path_prefix, f'{safe_prompt}.mp4'), codec='libx264')

    print(f'Demo outputs saved to {save_path_prefix}')


def check_args(args):
    assert os.path.isfile(args.input_path) or os.path.isdir(args.input_path), (
        f'Provided input path does not exist: {args.input_path}'
    )
    args.image_level = False
    if os.path.isfile(args.input_path):
        ext = os.path.splitext(args.input_path)[1].lower()
        assert ext in ('.jpg', '.jpeg', '.png', '.mp4'), (
            f"Input file extension must be one of ['.jpg', '.jpeg', '.png', '.mp4'], got '{ext}'"
        )
        if ext in ('.jpg', '.jpeg', '.png'):
            args.image_level = True
            print('Detected image input; using image-level configuration.')

    if not args.image_level:
        args.HSA = True
        args.use_cme_head = True
        print('Detected video / frame directory input; using video-level configuration.')

    if not args.resume or not os.path.isfile(args.resume):
        raise FileNotFoundError(
            f"Checkpoint not found: '{args.resume}'. "
            "Please pass `--resume /path/to/geolav_checkpoint.pth` (see README.md Model Zoo)."
        )


if __name__ == '__main__':
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    parser = argparse.ArgumentParser('GeoLaV demo script', parents=[opts.get_args_parser()])
    parser.add_argument('--input_path', default=None, type=str, required=True,
                        help='Path to an .mp4 video, a folder of frames, or a single image')
    parser.add_argument('--text_prompts', default=[''], type=str, required=True, nargs='+',
                        help='One or more referring expressions')
    parser.set_defaults(output_dir='demo_output')

    args = parser.parse_args()
    check_args(args)
    main(args)
