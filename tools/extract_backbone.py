#!/usr/bin/env python
"""
Extract Backbone Weights from MAE Pretrained Checkpoint.

This script extracts the backbone weights from a full model checkpoint
and saves them separately for use in fine-tuning.

Usage:
    # Extract from latest checkpoint in work_dir
    python tools/extract_backbone.py --work-dir work_dirs/mae_pretrain_v2l_obj365

    # Extract from specific checkpoint
    python tools/extract_backbone.py --checkpoint work_dirs/mae_pretrain_v2l_obj365/epoch_30.pth

    # Specify output path
    python tools/extract_backbone.py --checkpoint work_dirs/mae_pretrain_v2l_obj365/epoch_30.pth \
        --output backbone_mae_pretrained.pth
"""
import argparse
import os
import sys
import torch
import glob


def parse_args():
    parser = argparse.ArgumentParser(description='Extract backbone weights from checkpoint')
    parser.add_argument('--config', type=str, default=None,
                       help='config file (used for model definition)')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='path to checkpoint file')
    parser.add_argument('--work-dir', type=str, default=None,
                       help='work directory to find latest checkpoint')
    parser.add_argument('--output', type=str, default=None,
                       help='output path for backbone weights')
    parser.add_argument('--prefix', type=str, default='backbone.',
                       help='prefix to filter backbone weights (default: backbone.)')
    return parser.parse_args()


def extract_backbone_weights(checkpoint_path: str, output_path: str = None, prefix: str = 'backbone.') -> dict:
    """
    Extract backbone weights from a checkpoint.

    Args:
        checkpoint_path: Path to the full model checkpoint
        output_path: Path to save the extracted backbone weights
        prefix: Prefix to filter weights (default: 'backbone.')

    Returns:
        Dictionary of backbone weights
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        meta = checkpoint.get('meta', {})
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
        meta = checkpoint.get('meta', {})
    else:
        state_dict = checkpoint
        meta = {}

    # Filter to only backbone keys
    backbone_state = {}
    removed_prefix = prefix.rstrip('.')

    for key, value in state_dict.items():
        if key.startswith(prefix):
            # Remove prefix for cleaner output
            new_key = key[len(prefix):]
            backbone_state[new_key] = value
        else:
            # Keep the original key
            backbone_state[key] = value

    if not backbone_state:
        print("Warning: No backbone weights found in checkpoint!")
        return None

    # Print summary
    print(f"\nExtracted {len(backbone_state)} backbone weight tensors:")
    total_params = 0
    for key, value in list(backbone_state.items())[:5]:
        num_params = value.numel()
        total_params += num_params
        print(f"  - {key}: {value.shape} ({num_params:,} params)")
    if len(backbone_state) > 5:
        print(f"  ... and {len(backbone_state) - 5} more tensors")
        for key, value in list(backbone_state.items())[-3:]:
            num_params = value.numel()
            total_params += num_params
            print(f"  - {key}: {value.shape} ({num_params:,} params)")
    print(f"\nTotal parameters: {total_params:,}")

    # Save to output path
    if output_path is None:
        work_dir = os.path.dirname(checkpoint_path) or '.'
        basename = os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_path = os.path.join(work_dir, f"{basename}_backbone_only.pth")

    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    save_dict = {
        'state_dict': backbone_state,
        'meta': {
            **meta,
            'extracted_from': checkpoint_path,
            'prefix_removed': prefix,
        }
    }

    torch.save(save_dict, output_path)
    print(f"\nSaved backbone weights to: {output_path}")

    # Also save with epoch info if available
    if 'epoch' in meta:
        epoch = meta['epoch']
        output_with_epoch = output_path.replace('.pth', f'_epoch{epoch}.pth')
        torch.save(save_dict, output_with_epoch)
        print(f"Saved copy with epoch info: {output_with_epoch}")

    return backbone_state


def find_latest_checkpoint(work_dir: str) -> str:
    """Find the latest checkpoint in the work directory."""
    # Pattern for epoch checkpoints
    epoch_pattern = os.path.join(work_dir, 'epoch_*.pth')
    iter_pattern = os.path.join(work_dir, 'iter_*.pth')

    epoch_ckpts = sorted(glob.glob(epoch_pattern), key=lambda x: int(x.split('epoch_')[1].split('.')[0]))
    iter_ckpts = sorted(glob.glob(iter_pattern), key=lambda x: int(x.split('iter_')[1].split('.')[0]))

    if epoch_ckpts:
        return epoch_ckpts[-1]
    elif iter_ckpts:
        return iter_ckpts[-1]
    else:
        # Try just any .pth file
        any_pattern = os.path.join(work_dir, '*.pth')
        any_ckpts = sorted(glob.glob(any_pattern))
        if any_ckpts:
            return any_ckpts[-1]

    return None


def main():
    args = parse_args()

    # Find checkpoint
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    elif args.work_dir:
        checkpoint_path = find_latest_checkpoint(args.work_dir)
        if checkpoint_path:
            print(f"Found latest checkpoint: {checkpoint_path}")
        else:
            print(f"Error: No checkpoints found in {args.work_dir}")
            sys.exit(1)
    else:
        print("Error: Must specify either --checkpoint or --work-dir")
        sys.exit(1)

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    # Extract backbone weights
    extract_backbone_weights(
        checkpoint_path,
        output_path=args.output,
        prefix=args.prefix
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
