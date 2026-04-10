# 🚀 Stage 1 Quick Start Guide

**TL;DR**: Copy-paste commands to get training running in 5 minutes.

---

## ⏱️ 5-Minute Setup

### 1. Install Dependencies (2 min)
```bash
pip install -r requirements.txt
```

### 2. Prepare Data Structure
Create this directory layout:
```
./data/
├── synthetic_composites/    # Your X_*.png files (clip composites)
├── macs_type_y_raw/         # Raw MACS frames (~80k)
└── macs_type_y_processed/   # Auto-created by preprocessing
```

If you don't have real data yet, create dummy data for testing:
```bash
python create_test_data.py --domain-a-size 10 --domain-b-size 200
```

### 3. Preprocess MACS (20 min, one-time)
```bash
# Deduplicates and resizes MACS dataset
python train.py config.yaml --preprocess-macs
```

Expected output:
```
[MACS] Found 80000 images, starting deduplication...
[MACS] Deduplication complete:
  Input: 80000
  Kept: 19824  # 70% removed as duplicates
  Removed as duplicates: 60176
```

### 4. Start Training (6-8 hours)
```bash
# Train CUT model for domain adaptation
python train.py config.yaml --device cuda
```

### 5. Monitor Progress (real-time)
```bash
# In a separate terminal:
tensorboard --logdir ./logs/stage1
# Then open http://localhost:6006
```

**What to watch for**:
- `eval/fid`: Should drop to ~35–40 by epoch 80
- `train/loss`: Should generally decrease
- Sample translations: Clip should be preserved with OR appearance

---

## 🛑 Stopping Training

Training **automatically stops** when:
- FID doesn't improve for 15 epochs
- OR manually with `Ctrl+C`

Best checkpoint saved to: **`./checkpoints/stage1/stage1_best.pt`**

---

## ⚠️ If Something Goes Wrong

### Out of Memory
```yaml
# Edit config.yaml:
batch_size: 4  # was 8
encoder_frozen_blocks: 2
```

### FID Not Improving
```bash
# Check that data is in the right place
ls -la ./data/synthetic_composites/
ls -la ./data/macs_type_y_processed/

# If MACS processed is empty, run preprocessing:
python train.py config.yaml --preprocess-macs
```

### Clip Disappearing
```yaml
# Edit config.yaml:
lambda_identity: 1.0  # increase from 0.5
augmentation:
  domain_a:
    color_jitter: 0.1  # reduce from 0.4
```

---

## 📊 After Training: What's Ready?

When you see:
```
[Training] Completed!
[Training] Best model saved to: ./checkpoints/stage1/stage1_best.pt
```

You have:
- ✅ Trained CUT model that translates synthetic→real OR appearance
- ✅ Checkpoint ready for Stage 2 (pose-specific fine-tuning)
- ✅ TensorBoard logs showing training dynamics

---

## 🔄 Resume Training from Checkpoint

```bash
python train.py config.yaml \
  --device cuda \
  --load-checkpoint ./checkpoints/stage1/stage1_latest.pt
```

---

## 🖼️ Translate Images

```python
from inference import Stage1Inference

# Load trained model
inf = Stage1Inference(
    './checkpoints/stage1/stage1_best.pt',
    'config.yaml',
    device='cuda'
)

# Translate single image
translated = inf.translate_image('./data/synthetic_composites/X_001.png')
translated.save('./output.png')

# Or entire directory
inf.translate_directory(
    './data/synthetic_composites',
    './translated_outputs'
)
```

---

## 📈 Expected Results

| Metric | Value |
|--------|-------|
| Training time (RTX 3090) | 6–8 hours |
| Best FID | 35–40 |
| Final checkpoint size | ~200 MB |
| Peak VRAM usage | ~18 GB (batch_size=8) |

---

## 📖 More Details

- **Full documentation**: See [README_STAGE1.md](README_STAGE1.md)
- **Hyperparameter recipes**: See [QUICK_REFERENCE.py](QUICK_REFERENCE.py)
- **System summary**: See [STAGE1_SUMMARY.md](STAGE1_SUMMARY.md)

---

## ✨ Key Points

1. **Domain A** (synthetic) is cycled/repeated; Domain B (real) is sampled
2. **Augmentation is asymmetric**: Heavy on A, conservative on B
3. **FID-based stopping**: Auto early stops when converged
4. **Red flags are logged**: Watch stdout for mode collapse, clip disappearance, color shift
5. **TensorBoard is your friend**: Always monitor `eval/fid` and sample translations

---

## 🎯 Success Criteria

You're done when:
- [ ] FID plateaus around 35–40
- [ ] Clip clearly preserved in translations
- [ ] OR appearance (texture, vignetting) is realistic
- [ ] No color collapse or distortion
- [ ] `stage1_best.pt` exists

→ Ready for Stage 2! 🎉

---

**Questions?** Check the detailed docs or QUICK_REFERENCE.py for common recipes.
