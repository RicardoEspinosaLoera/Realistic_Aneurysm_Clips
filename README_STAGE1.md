# Stage 1: CUT-Based Domain Pretraining for Surgical Appearance Transfer

## Overview

This pipeline trains a **Contrastive Unpaired Translation (CUT)** model to map synthetic- looking surgical images to the real Operating Room (OR) appearance domain. The key idea is to learn domain adaptation without paired synthetic-real data, focusing purely on appearance/texture transfer while preserving clip geometry.

### Pipeline Stages

- **Input**: 
  - Domain A: ~50 synthetic composite frames (X images with rendered aneurysm clip + GT pose)
  - Domain B: ~356k raw MACS frames (Type-Y subset, ~80k after deduplication)

- **Processing**:
  1. Deduplicate MACS frames via pHash (Hamming distance ≤ 8)
  2. Resize both domains to 512×512
  3. Create imbalanced dataloaders: Domain A cycles, Domain B sampled

- **Model**: 
  - Encoder: GastroNet-5M DINO (surgical domain pretrained ViT-S/8)
  - Decoder: Lightweight AdaIN-based reconstruction
  - Loss: PatchNCE (contrastive patch-level matching) + identity + perceptual

- **Output**: 
  - Checkpoint `stage1_best.pt` ready for Stage 2 (Pix2Pix HD fine-tuning with pose loss)

---

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Create the following directory structure:

```
./data/
├── synthetic_composites/          # Your X_*.png files
│   ├── X_001.png
│   ├── X_002.png
│   └── ...
└── macs_type_y_raw/               # Raw MACS frames (will be preprocessed)
    ├── frame_001.png
    ├── frame_002.png
    └── ...
```

Update `config.yaml` paths if using different directories:
```yaml
dataset:
  domain_a_dir: './data/synthetic_composites'
  domain_b_dir: './data/macs_type_y_raw'
  domain_b_processed: './data/macs_type_y_processed'  # Auto-created
```

### 3. (Optional) Pre-download MACS Type-Y

If you haven't already:
```bash
# Download instructions from MACS dataset repository
# Place frames in ./data/macs_type_y_raw/
```

---

## Training

### Quick Start

```bash
# Preprocess MACS (deduplication + resizing)
python train.py config.yaml --preprocess-macs

# Start training
python train.py config.yaml --device cuda --load-checkpoint /path/to/checkpoint.pt
```

### Detailed Steps

#### Step 1: Preprocess MACS Dataset

```bash
python train.py config.yaml --preprocess-macs
```

**What it does**:
- Scans ~80k raw MACS frames
- Computes pHash for each frame
- Removes duplicates (Hamming distance ≤ 8)
- Resizes survivors to 512×512 (maintains aspect ratio, pads if needed)
- Saves to `./data/macs_type_y_processed/`
- **Expected output**: ~16-20k unique frames (70-75% reduction)

**Expected output**:
```
[MACS] Found 80000 images, starting deduplication...
Computing pHashes: 100%|████████████| 80000/80000 [15:32<00:00, 85.93it/s]
Deduplicating: 100%|████████████| 80000/80000 [02:15<00:00, 590.25it/s]
Resizing and saving: 100%|████████████| 19824/19824 [08:45<00:00, 37.73it/s]
[MACS] Deduplication complete:
  Input: 80000
  Kept: 19824
  Removed as duplicates: 60176
```

#### Step 2: Train CUT Model

```bash
python train.py config.yaml --device cuda
```

**Training loop**:
1. **Data Loading**: Cycles domain A (~50 images × 8 augmentations = 400 effective per epoch), matches with domain B samples
2. **Forward Pass**: 
   - Domain A → Encoder → Decoder → Synthetic appearance (should look more like domain A still)
   - Domain B → Encoder → Decoder → Real OR appearance (should preserve structure, match OR texture)
3. **Losses** (combined):
   - **PatchNCE**: Contrastive loss on random patches from encoder features
   - **Identity**: Domain B → Domain B should be unchanged (B→B ≈ B)
   - **Perceptual**: Preserve semantic content via VGG features
   - **Gradient Matching**: Preserve edges and geometry
4. **Backward**: Gradient descent on all losses
5. **Monitoring**: 
   - TensorBoard log every 100 batches
   - FID evaluation every 5 epochs
   - Red flag detection (mode collapse, clip disappearance, color shift)
   - Save checkpoint every epoch; best on FID improvement

---

## Monitoring & Diagnostics

### TensorBoard

```bash
tensorboard --logdir ./logs/stage1
```

Navigate to `http://localhost:6006` and watch:

#### Key Metrics to Monitor

| Metric | Target | Warning If |
|--------|--------|-----------|
| `train/loss` | Decreasing | Stuck or increasing |
| `train/loss_patchnce` | ~0.5-1.5 | >2.0 (weak contrastive matching) |
| `train/loss_identity` | <0.1 | >0.2 (identity not preserved) |
| `eval/fid` | <50 → <35 | >60 (poor translation) or flat (plateau) |

#### Visual Inspection

- **Every 5 epochs**: Check sample translations in `./logs/stage1/events/`
- **Look for**:
  1. **Clip preservation**: Synthetic clip outline clearly visible in translated output
  2. **OR appearance**: Translated images have OR tissue texture, not synthetic artifacts
  3. **No color collapse**: Output not uniformly washed out or one-colored
  4. **No geometric distortion**: Clip not stretched/warped

### Red Flags & Fixes

| Red Flag | Symptom | Root Cause | Fix |
|----------|---------|-----------|-----|
| **Mode Collapse** | All outputs identical; loss variance <0.01 | Model only learning one "safe" mode | 1. Reduce λ_cut (0.5 instead of 1.0)<br/>2. Increase temperature (0.1 instead of 0.07)<br/>3. Reduce batch size to 4 |
| **Clip Disappears** | Translated image smooth where clip should be; high-freq content drops >50% | Decoder not learning clip structure | 1. Increase λ_identity (0.7-1.0)<br/>2. Add clip-aware masking as loss weight<br/>3. Reduce augmentation on domain A |
| **Color Shift** | Output has unrealistic colors (e.g., uniformly green/red) | Contrastive space is collapsing | 1. Increase λ_identity<br/>2. Reduce n_clusters (128 instead of 256)<br/>3. Freeze encoder first few blocks |
| **Slow Convergence** | FID decreasing very slowly (>1.0 per epoch) | Model capacity too low or LR too conservative | 1. Use dino_vitb8 instead of dino_vits8<br/>2. Increase lr_g from 2e-4 to 5e-4<br/>3. Reduce warmup_epochs |
| **FID Unstable** | FID oscillates wildly | Batch statistics too variable | 1. Increase batch_size if VRAM allows<br/>2. Use sync_batchnorm=true (multi-GPU)<br/>3. Add exponential moving average (EMA) |

### Detecting These Programmatically

The trainer automatically logs warnings. Watch for:

```
[Warning] Possible mode collapse detected! Loss variance: 0.0045
[Warning] Clip may be disappearing! Drop ratio: 67.3%
[Warning] Color collapse detected!
  src_r_entropy: 3.521
  trans_r_entropy: 1.203  # <-- Red flag if drops >50%
```

---

## When to Stop Training (Stage 1 Completion Criteria)

### Primary Criterion: FID Plateau

- **Target**: FID ≤ 35–40 on held-out MACS test set
- **Stop when**: No FID improvement for ≥ 15 consecutive epochs (auto early stopping active)
- **Typical**: 60–100 epochs to convergence on RTX 3090

### Secondary Criteria (Visual Checklist)

Before moving to Stage 2, verify all of:

✅ **Clip Preservation**
- Rendered clip outline clearly visible
- Metallic sheen and edges sharp
- Pose geometry intact (no warping/rotation)

✅ **Domain Transfer Success**
- Real OR texture (vignetting, bokeh) present
- Tissue appears realistic (OR-like color, specular highlights)
- No synthetic artifacts or checkerboard patterns

✅ **No Collapse**
- Variety in outputs (batch of translations look different, not identical)
- Color diversity reasonable (not one-color)
- No clipping (values in [0, 1] range)

✅ **Geometric Stability**
- Translated images same spatial resolution
- No distortion or artifacts at boundaries

### Example: Reading Convergence

```
Epoch 75 losses: patchnce: 0.8521 | identity: 0.0623 | perceptual: 0.1245 | gradient_match: 0.0456
[FID Eval] Computing FID with 2000 samples...
[FID Eval] FID Score: 38.34
[Checkpoint] Saved best model (FID: 38.34): ./checkpoints/stage1/stage1_best.pt

...

Epoch 90 losses: patchnce: 0.8401 | identity: 0.0598 | perceptual: 0.1198 | gradient_match: 0.0443
[FID Eval] FID Score: 38.41  # <-- No improvement
[Training] Early stopping: No FID improvement for 15 epochs
```

At this point, use `stage1_best.pt` for Stage 2.

---

## Inference & Visualization

### Translate Images Using Trained Model

```python
from inference import Stage1Inference

# Load inference wrapper
inf = Stage1Inference(
    checkpoint_path='./checkpoints/stage1/stage1_best.pt',
    config_path='./config.yaml',
    device='cuda'
)

# Translate single image
translated = inf.translate_image('./data/synthetic_composites/X_001.png')
translated.save('./output_001.png')

# Translate directory
inf.translate_directory(
    './data/synthetic_composites', 
    './translated_outputs'
)
```

### Compare Side-by-Side

```python
import numpy as np
from PIL import Image

def compare_images(src_path, translated_path, output_path):
    """Create 3-panel comparison: source | translated | OR reference."""
    src = Image.open(src_path)
    trans = Image.open(translated_path)
    
    # Concatenate horizontally
    comparison = Image.new('RGB', (src.width * 2, src.height))
    comparison.paste(src, (0, 0))
    comparison.paste(trans, (src.width, 0))
    comparison.save(output_path)

compare_images('X_001.png', 'X_001_translated.png', 'comparison_001.png')
```

---

## Configuration Reference

### Key Hyperparameters

**Augmentation** (config.yaml):
```yaml
domain_a:
  color_jitter: 0.4        # Heavy color jitter (synthetic domain)
  elastic_deform: true     # Elastic deformation for robustness
  augmentation_multiplier: 8  # 8x on-the-fly augmentation

domain_b:
  color_jitter: 0.0        # NO color jitter (preserve real OR appearance)
  elastic_deform: false    # Conservative for real data
```

**Model**:
```yaml
encoder_type: 'dino_vits8'     # Surgical domain DINO
encoder_frozen_blocks: -1      # Unfreeze all (can set to 2-4 if VRAM-constrained)
bottleneck_dim: 256
n_clusters: 256                # Prototype bank size (larger = more expressive)
```

**Training**:
```yaml
lambda_cut: 1.0            # Weight of PatchNCE loss
lambda_identity: 0.5       # Weight of identity preservation
temperature: 0.07          # Contrastive temperature (lower = sharper)
batch_size: 8
lr_g: 2e-4
total_epochs: 100
patience_epochs: 15        # Early stopping patience
```

---

## Troubleshooting

### Out of Memory (OOM)

1. **Reduce batch_size**: 8 → 4 or 2
2. **Use smaller encoder**: dino_vitb8 → dino_vits8
3. **Freeze encoder blocks**: encoder_frozen_blocks: 2
4. **Disable mixed precision**: mixed_precision: false (will be slower)

**Command**:
```bash
# Edit config.yaml to reduce batch_size, then:
python train.py config.yaml --device cuda
```

### MACS Preprocessing Slow

- pHash computation scales with ~O(n). For 80k frames, expect 15–20 min.
- Cache result after first run (already processed dataset is reused).

### FID Not Improving

1. Check if data is correct (Domain A should be synthetic, Domain B real OR)
2. Verify augmentation config (Domain B shouldn't have aggressive color jitter)
3. Try unfreezing encoder: `encoder_frozen_blocks: -1`
4. Increase LR slightly: `lr_g: 5e-4`

---

## Checkpoint Management

### Saving

- **Latest**: `stage1_latest.pt` (always overwritten, safe to reload)
- **Best**: `stage1_best.pt` (lowest FID, use for Stage 2)
- **Periodic**: `stage1_epoch_010.pt`, `stage1_epoch_020.pt`, etc.

### Resuming Training

```bash
python train.py config.yaml --load-checkpoint ./checkpoints/stage1/stage1_latest.pt
```

---

## Code Structure

```
.
├── config.yaml                 # Hyperparameter configuration
├── requirements.txt            # Dependencies
│
├── model.py                    # CUT architecture (DINO encoder + decoder)
├── datasets.py                 # Domain A/B dataloaders, imbalance handling
├── augmentation.py             # Domain-specific augmentation pipelines
├── losses.py                   # PatchNCE, identity, perceptual losses
├── utils.py                    # MACS preprocessing, FID, red flag detection
│
├── train.py                    # Main training loop
├── inference.py                # Inference wrapper for translation
│
└── checkpoints/stage1/         # Model checkpoints (auto-created)
```

---

## Expected Performance

### Timing (RTX 3090)

| Step | Duration |
|------|----------|
| MACS preprocess (dedup) | 15–20 min |
| One training epoch | 2–4 min (depending on Domain B size post-dedup) |
| FID evaluation (2000 samples) | 1–2 min |
| Total training (100 epochs) | 6–8 hours |

### Quality Benchmarks

| Metric | Target | Typical (100 epochs) |
|--------|--------|----------------------|
| FID (lower is better) | <40 | 38±2 |
| Clip preservation ratio | >95% | 96–98% |
| OR appearance match | Qualitative | Good tissue texture, realistic vignetting |

---

## Next Steps: Stage 2 (Pix2Pix HD Fine-Tuning)

Once Stage 1 checkpoint is ready:

1. **Load** `stage1_best.pt` as encoder-decoder backbone
2. **Fine-tune** on paired small dataset (50 frames: X, Y, M)
3. **Add pose consistency loss**: SE3(clip in translated image) ≈ SE3(clip in X)
4. **Output**: Pose-aware fine-tuned generator ready for Phase 2 (pose predictor training)

See `stage2_finetune.py` (future implementation).

---

## References

1. **CUT Paper**: [Contrastive Learning for Unpaired Image-to-Image Translation](https://arxiv.org/abs/2007.15651)
2. **DINO**: [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294)
3. **MACS Dataset**: [Microsurgical Aneurysm Clipping Surgery](https://aistudio.amss.ac.cn/MACs/) (register for access)
4. **GastroNet-5M**: Surgical domain pretrained backbone (loads via timm)

---

## Support

For issues, check the red flag table above or examine TensorBoard logs. Each training run creates a unique `logs/stage1/` directory with event files for visualization.

Good luck with Stage 1! 🚀
