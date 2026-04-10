"""
Quick Reference & Common Recipes for Stage 1 Training

This module provides helper functions and quick commands for common tasks.
"""

# ============================================================================
# QUICK START: One-Liner Commands
# ============================================================================

# (From workspace root directory)

# 1. Install everything
# pip install -r requirements.txt

# 2. Create test data for debugging
# python create_test_data.py --domain-a-size 10 --domain-b-size 200

# 3. Preprocess real MACS data (one-time, ~20 min)
# python train.py config.yaml --preprocess-macs

# 4. Train from scratch
# python train.py config.yaml --device cuda

# 5. Resume from checkpoint
# python train.py config.yaml --device cuda --load-checkpoint checkpoints/stage1/stage1_latest.pt

# 6. Monitor training
# tensorboard --logdir ./logs/stage1

# ============================================================================
# HYPERPARAMETER RECIPES
# ============================================================================

# RECIPE: Small VRAM (RTX 3060 / 12GB)
# - Edit config.yaml:
#   batch_size: 4  (was 8)
#   encoder_frozen_blocks: 2  (freeze first 2 blocks)
#   n_clusters: 128  (was 256)
#   lr_g: 1e-4  (slightly lower)
# - Also reduce patchnce frequency or use smaller patches

# RECIPE: Large VRAM (RTX 4090 / 24GB)
# - batch_size: 16 or 32 (faster training)
# - encoder_frozen_blocks: -1 (unfreeze all, more expressive)
# - n_clusters: 512 (larger prototype bank)
# - lr_g: 5e-4 (faster convergence)

# RECIPE: Fast Training (30-50 epochs, lower quality)
# - lambda_cut: 0.5 (weaker contrastive, faster)
# - temperature: 0.15 (softer contrastive)
# - lr_g: 5e-4  (aggressive learning)
# - warmup_epochs: 2  (shorter warmup)
# - patience_epochs: 5  (early stop sooner)

# RECIPE: High Quality (100+ epochs, slow but best)
# - lambda_cut: 1.0 (strong contrastive)
# - lambda_identity: 1.0 (strong identity preservation)
# - temperature: 0.05 (sharp contrastive)
# - lr_g: 2e-4  (conservative)
# - warmup_epochs: 10  (longer warmup)
# - patience_epochs: 20  (allow more epochs)

# RECIPE: Clip Preservation Priority (fix disappearing clips)
# - lambda_identity: 1.0 (increase from 0.5)
# - augmentation.domain_a.color_jitter: 0.2 (reduce color variation)
# - augmentation.domain_a.elastic_deform: false (reduce deformation)
# - model.bottleneck_dim: 512 (increase capacity for details)

# RECIPE: Appearance Transfer Priority (OR texture matching)
# - lambda_cut: 2.0 (strong contrastive)
# - lambda_identity: 0.1 (allow more changes)
# - temperature: 0.03 (very sharp contrastive)
# - model.n_clusters: 512 (larger feature bank)

# ============================================================================
# MONITORING RECIPES
# ============================================================================

# Watch for mode collapse (diagnostic from stdout):
# [Warning] Possible mode collapse detected! Loss variance: 0.0045
# 
# Fix: Reduce lambda_cut to 0.5, increase temperature to 0.1

# Watch for clip disappearance:
# [Warning] Clip may be disappearing! Drop ratio: 67.3%
#
# Fix: Increase lambda_identity to 1.0, reduce color_jitter on domain_a

# Watch for color collapse:
# [Warning] Color collapse detected!
#   src_r_entropy: 3.521
#   trans_r_entropy: 1.203
#
# Fix: Reduce n_clusters to 128, increase identity loss

# Good convergence signal:
# - FID decreases monotonically (or with small noise)
# - FID plateaus around 35-40 after 60-80 epochs
# - Identity loss stays <0.1
# - Sample translations show clear clip + OR appearance

# ============================================================================
# EVALUATION RECIPES
# ============================================================================

# 1. Compute FID on held-out test set (after training)
# python -c "
# from inference import Stage1Inference
# from utils import FIDEvaluator
# import torch
# from datasets import DomainBDataset
#
# inf = Stage1Inference('./checkpoints/stage1/stage1_best.pt', 'config.yaml')
# dataset_b = DomainBDataset('./data/macs_type_y_processed', {'dataset': {'image_size': 512}})
#
# evaluator = FIDEvaluator()
# fid = evaluator.compute_fid(
#     torch.stack([dataset_b[i] for i in range(100)]),
#     torch.stack([inf.translate_image(path).unsqueeze(0) for path in dataset_b.image_paths[:100]])
# )
# print(f'FID: {fid:.2f}')
# "

# 2. Visual inspection: compare single translation
# python -c "
# from inference import Stage1Inference
# 
# inf = Stage1Inference('./checkpoints/stage1/stage1_best.pt', 'config.yaml')
# translated = inf.translate_image('./data/synthetic_composites/X_001.png')
# translated.save('./debug_X_001_translated.png')
# print('Saved to ./debug_X_001_translated.png')
# "

# 3. Clip presence score (is clip still visible?)
# python -c "
# from utils import ClipDisappearanceDetector
# from inference import Stage1Inference
# import torch
#
# inf = Stage1Inference('./checkpoints/stage1/stage1_best.pt', 'config.yaml')
# src = torch.randn(1, 3, 512, 512)
# trans = inf.translate_image('./data/synthetic_composites/X_001.png')
#
# disappeared, drop_ratio = ClipDisappearanceDetector.detect_disappearance(src, trans.unsqueeze(0))
# print(f'Drop ratio: {drop_ratio:.2%}')
# print(f'Disappeared: {disappeared}')
# "

# ============================================================================
# TROUBLESHOOTING RECIPES
# ============================================================================

# Issue: "CUDA out of memory"
# Fix: 
#   1. Reduce batch_size to 4 or 2
#   2. Freeze first 2 blocks: encoder_frozen_blocks: 2
#   3. Use smaller encoder: encoder_type: 'dino_vits8' (already default)
#   4. Disable mixed precision: mixed_precision: false

# Issue: "FID not improving quickly"
# Fix:
#   1. Check data: Domain A should be synthetic (lighter, more uniform), Domain B real OR
#   2. Increase learning rate: lr_g: 5e-4 or 1e-3
#   3. Unfreeze encoder: encoder_frozen_blocks: -1
#   4. Increase temperature (softer matching): temperature: 0.15

# Issue: "Clip disappearing in translations"
# Fix:
#   1. Increase identity loss: lambda_identity: 1.0
#   2. Reduce augmentation on domain A:
#      color_jitter: 0.1
#      elastic_deform: false
#   3. Increase bottleneck capacity: bottleneck_dim: 512

# Issue: "Training stuck (loss not decreasing)"
# Fix:
#   1. Check learning rate (might be too low): lr_g: 5e-4
#   2. Check if data is correctly split by domain (check train.py stdout)
#   3. Try unfreezing encoder: encoder_frozen_blocks: -1
#   4. Increase gradient clip: gradient_clip: 5.0

# Issue: "MACS preprocessing hanging"
# Fix:
#   1. Check if input directory exists: ./data/macs_type_y_raw/
#   2. Check permissions: ls -la ./data/macs_type_y_raw/
#   3. Sample first 1000 files: 
#      find ./data/macs_type_y_raw/ -name '*.png' | head -1000 > /tmp/sample.txt
#   4. Run preprocessing with verbose timing:
#      python train.py config.yaml --preprocess-macs 2>&1 | tee preproc.log

# ============================================================================
# CHECKPOINT & MODEL RECIPES
# ============================================================================

# Save checkpoint for archive
# cp checkpoints/stage1/stage1_best.pt checkpoints/stage1/stage1_best_epoch50_fid35.pt

# Load checkpoint and check quality
# python -c "
# import torch
# state = torch.load('./checkpoints/stage1/stage1_best.pt')
# print('Model trained for', state['epoch'], 'epochs')
# print('Best FID:', state['best_fid'])
# print('Checkpoint step:', state['global_step'])
# "

# Export model for deployment (inference only, no training)
# python -c "
# from inference import Stage1Inference
# inf = Stage1Inference('./checkpoints/stage1/stage1_best.pt', 'config.yaml')
# # Model is now ready for production inference via inf.translate_image()
# "

# ============================================================================
# DATASET RECIPES
# ============================================================================

# Create small test dataset (10 synthetic, 200 MACS frames) for debugging
# python create_test_data.py --domain-a-size 10 --domain-b-size 200

# Create larger test dataset
# python create_test_data.py --domain-a-size 50 --domain-b-size 5000

# Manually check deduplication stats
# python -c "
# from utils import MACSPreprocessor
# from pathlib import Path
#
# prep = MACSPreprocessor('./data/macs_type_y_raw', './data/macs_type_y_processed', 512, 8)
# stats = prep.deduplicate_and_resize(verbose=True)
# print(stats)
# "

# List domain B frames after processing
# ls -lh ./data/macs_type_y_processed/ | wc -l

# ============================================================================
# TENSORBOARD & LOGGING RECIPES
# ============================================================================

# Start TensorBoard
# tensorboard --logdir ./logs/stage1 --port 6006

# View specific run
# tensorboard --logdir ./logs/stage1/runs/2024-05-15

# Export scalar as CSV
# python -c "
# from tensorboard.backend.event_processing import event_accumulator
# import pandas as pd
#
# ea = event_accumulator.EventAccumulator('./logs/stage1')
# ea.Reload()
# fid_values = ea.Scalars('eval/fid')
# df = pd.DataFrame([(s.wall_time, s.step, s.value) for s in fid_values], 
#                   columns=['time', 'step', 'fid'])
# df.to_csv('fid_curve.csv', index=False)
# print(df)
# "

# ============================================================================
# PRODUCTION DEPLOYMENT RECIPES
# ============================================================================

# After Stage 1 completes, use checkpoint for Stage 2:
# 1. Copy checkpoint:
#    cp ./checkpoints/stage1/stage1_best.pt ./checkpoints/stage2/stage1_pretrained.pt
#
# 2. In stage2_finetune.py, load:
#    model.load_state_dict(torch.load('./checkpoints/stage2/stage1_pretrained.pt')['model_state_dict'])
#
# 3. Fine-tune on paired {X, Y, M} data with pose consistency loss

# Quick sanity check before Stage 2:
# python -c "
# import torch
# from model import CUTModel
# from inference import Stage1Inference
# import yaml
#
# with open('config.yaml') as f:
#     config = yaml.safe_load(f)
#
# # Load
# inf = Stage1Inference('./checkpoints/stage1/stage1_best.pt', 'config.yaml')
#
# # Test batch
# test_img = torch.randn(4, 3, 512, 512).to('cuda')
# with torch.no_grad():
#     output, features = inf.model.generator(test_img)
#
# print(f'Input shape: {test_img.shape}')
# print(f'Output shape: {output.shape}')
# print(f'Features shape: {features.shape}')
# print(f'Output range: [{output.min():.2f}, {output.max():.2f}]')
# print('✓ Model ready for Stage 2!')
# "

print("Quick Reference Guide Loaded. See docstring for recipes.")
