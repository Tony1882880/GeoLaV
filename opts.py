import argparse


def get_args_parser():
    parser = argparse.ArgumentParser('GeoLaV training and evaluation scripts.', add_help=False)

    # Training hyperparameters (ECCV 2026 Paper Sec. 4.1)
    # Stage I (RefCOCO/+/g): 6 epochs, lr=1e-4 decayed to 2e-5 (lr_drop=[4], lr_gamma=0.2)
    # Stage II (Ref-YouTube-VOS): 4 epochs, lr=2e-6; (MeViS): 2 epochs, lr=2e-6
    parser.add_argument('--lr', default=1e-4, type=float,
                        help="Initial learning rate for Adam/AdamW optimizer")
    parser.add_argument('--batch_size', default=4, type=int,
                        help="Total batch size across all GPUs for training")
    parser.add_argument('--batch_size_val', default=1, type=int,
                        help="Batch size for referring image segmentation evaluation")
    parser.add_argument('--num_frames', default=6, type=int,
                        help="Number of frames per training clip (video fine-tuning)")
    parser.add_argument('--weight_decay', default=0.0, type=float,
                        help="Weight decay (0.0 corresponds to standard Adam as in the paper)")
    parser.add_argument('--epochs', default=6, type=int,
                        help="Number of training epochs")
    parser.add_argument('--lr_drop', default=[4], type=int, nargs='+',
                        help="Epoch milestones at which learning rate decays by lr_gamma")
    parser.add_argument('--lr_gamma', default=0.2, type=float,
                        help="Multiplicative factor of learning rate decay (e.g., 1e-4 -> 2e-5 with 0.2)")
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help="Max norm for gradient clipping (0 to disable)")

    # Base model configuration (SAM2-Base+ backbone, 202M total params)
    parser.add_argument('--sam2_version', default='base', type=str, choices=['tiny', 'base', 'large'],
                        help="Version of SAM2 image encoder to use ('base' = SAM2-Base+, 202M params)")
    parser.add_argument('--roberta_path', default='roberta-base', type=str,
                        help="HuggingFace repo ID or local path for RoBERTa tokenizer")
    parser.add_argument('--disable_pred_obj_score', default=False, action='store_true',
                        help="Disable predicted object score")
    parser.add_argument('--motion_prompt', default=False, action='store_true',
                        help="Enable motion-based prompting")

    # Cross Modal Temporal Adapter (CMT) settings
    parser.add_argument('--HSA', action='store_true', default=False,
                        help="Use Hierarchical Selective Attention (HSA)")
    parser.add_argument('--HSA_patch_size', default=[8, 4, 2], type=int, nargs='+',
                        help="Patch sizes used in HSA")
    parser.add_argument('--adapter_dim', default=256, type=int,
                        help="Dimensionality of adapter layers")
    parser.add_argument('--fusion_stages_txt', default=[4, 8, 12], type=int, nargs='+',
                        help="Text encoder fusion stages")
    parser.add_argument('--fusion_stages', default=[1, 2, 3], nargs='+', type=int,
                        help="Visual encoder fusion stages")

    # Conditional Memory Encoder (CME) settings
    parser.add_argument('--use_cme_head', default=False, action='store_true',
                        help="Use Conditional Memory Encoder (CME)")
    parser.add_argument('--switch_mem', default='reweight', type=str, choices=['all_mask', 'reweight', 'avg'],
                        help="Memory switch strategy")
    parser.add_argument('--cme_decision_window', default=4, type=int,
                        help="Minimum number of frames considered between consecutive CME decisions")

    # GeoLaV distillation & teacher settings (Sec. 3.2 & 3.3)
    parser.add_argument('--vfm_teacher', default='facebook/dinov3-vitl16-pretrain-lvd1689m', type=str,
                        help="HuggingFace repo ID or local path for frozen VFM teacher (DINOv3-ViT-L). "
                             "Set to 'none' to disable VFM distillation.")
    parser.add_argument('--vfm_image_size', default=1024, type=int,
                        help="Input resolution for VFM teacher (1024 -> 64x64 patch tokens for ViT-L/16)")
    parser.add_argument('--teacher_3d', default='none', type=str, choices=['none', 'pi3', 'vggt'],
                        help="Frozen 3D-aware teacher for Geometry-Aware Distillation "
                             "('none' in Stage I; 'pi3' [default] or 'vggt' in Stage II)")
    parser.add_argument('--teacher_3d_path', default='', type=str,
                        help="HuggingFace repo ID or local path for 3D teacher "
                             "(defaults to 'yyfz233/Pi3' for pi3, 'facebook/VGGT-1B' for vggt)")
    parser.add_argument('--pi3_feat_type', default='encoder', type=str, choices=['encoder', 'decoder'],
                        help="Feature source from Pi3 ('encoder': 1024-d patch tokens; "
                             "'decoder': 2048-d multi-view decoded tokens)")
    parser.add_argument('--teacher_3d_image_size', default=896, type=int,
                        help="Input resolution for 3D teacher (896 -> 64x64 patch tokens for patch_size=14)")
    parser.add_argument('--lambda_vfm', default=0.4, type=float,
                        help="Loss weight for VFM cosine similarity distillation loss")
    parser.add_argument('--lambda_3d', default=0.2, type=float,
                        help="Loss weight for 3D geometry cosine similarity distillation loss")
    parser.add_argument('--save_feat_vis_dir', default=None, type=str,
                        help="Optional directory to save PCA feature visualizations during training")

    # Dataset settings
    parser.add_argument('--dataset_file', default='ytvos', type=str,
                        help="Dataset to use: ['ytvos', 'davis', 'mevis', 'refcoco', 'refcoco+', 'refcocog', 'all']")
    parser.add_argument('--coco_path', type=str, default='data/coco',
                        help="Path to COCO / RefCOCO dataset root")
    parser.add_argument('--novel_dir', type=str, default='train2014_novel',
                        help="Directory name (under coco_path) or absolute path containing synthesized novel views "
                             "(image_novel_1 .. image_novel_K)")
    parser.add_argument('--num_novel_views', default=5, type=int,
                        help="Number of synthesized novel views per COCO image in Stage I (paper: 5)")
    parser.add_argument('--selected_images_file', type=str, default=None,
                        help="Optional path to txt file listing selected COCO image stems for Stage I")
    parser.add_argument('--ytvos_path', type=str, default='data/ref-youtube-vos',
                        help="Path to Ref-YouTube-VOS dataset")
    parser.add_argument('--davis_path', type=str, default='data/ref-davis',
                        help="Path to Ref-DAVIS17 dataset")
    parser.add_argument('--mevis_path', type=str, default='data/MeViS_release',
                        help="Path to MeViS dataset")
    parser.add_argument('--max_size', default=1024, type=int,
                        help="Frame size for preprocessing")
    parser.add_argument('--augm_resize', default=False, action='store_true',
                        help="Enable data augmentation with random resizing")

    # General settings
    parser.add_argument('--output_dir', default='output', type=str,
                        help="Directory to save model outputs")
    parser.add_argument('--name_exp', default='default', type=str,
                        help="Experiment name for logging/saving")
    parser.add_argument('--device', default='cuda', type=str,
                        help="Device for computation ('cuda' or 'cpu')")
    parser.add_argument('--seed', default=0, type=int,
                        help="Random seed for reproducibility")
    parser.add_argument('--resume', default='', type=str,
                        help="Path to checkpoint for resuming training or for evaluation")
    parser.add_argument('--resume_optimizer', default=False, action='store_true',
                        help="Resume optimizer and scheduler state from checkpoint")
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help="Epoch to start training from (for resuming)")
    parser.add_argument('--eval', action='store_true',
                        help="Run evaluation instead of training (for RIS evaluation in Stage I)")
    parser.add_argument('--num_workers', default=4, type=int,
                        help="Number of worker threads for data loading")
    parser.add_argument('--no_distributed', action='store_true', default=False,
                        help="Disable distributed training")

    # Testing and evaluation settings
    parser.add_argument('--threshold', default=0.5, type=float,
                        help="Threshold for binary mask predictions")
    parser.add_argument('--split', default='valid', type=str, choices=['valid', 'valid_u', 'test'],
                        help="Dataset split for evaluation")
    parser.add_argument('--visualize', action='store_true',
                        help="Enable mask visualization during inference")
    parser.add_argument('--eval_clip_window', default=8, type=int,
                        help="Frame window size for evaluation")
    parser.add_argument('--set', type=str, default='val',
                        help="Subset to evaluate ('val' or other subsets)")
    parser.add_argument('--task', type=str, default='unsupervised',
                        choices=['semi-supervised', 'unsupervised'],
                        help="Evaluation task type for Ref-DAVIS17")
    parser.add_argument('--results_path', type=str, default='',
                        help="Path to folder containing sequence result folders")

    return parser
