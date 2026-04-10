"""
Stage 1 CUT Training Script: Domain Pretraining for Surgical Appearance Transfer

Pipeline:
1. Preprocess MACS dataset (deduplication + resizing)
2. Create paired dataloaders (Domain A: synthetic, Domain B: real MACS)
3. Train CUT model with PatchNCE loss
4. Monitor visual quality and FID metric
5. Save checkpoint when converged

Guidance: When to stop Stage 1
- FID plateaus for 15+ epochs
- Visual inspection: Translated images preserve clip geometry while matching OR appearance
- No clip disappearance or color collapse detected
- Checkpoint ready for Stage 2 (Pix2Pix HD fine-tuning with pose loss)
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import wandb
from pathlib import Path
import random
import numpy as np
import argparse
from tqdm import tqdm
from typing import Optional, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import local modules
from model import CUTModel, count_parameters
from datasets import create_cut_dataloaders, DomainADataset, DomainBDataset
from losses import PatchNCELoss, IdentityLoss, PerceptualLoss, GradientMatchingLoss
from utils import (
    MACSPreprocessor, FIDEvaluator, 
    ClipDisappearanceDetector, ColorShiftDetector, ModeCollapseDetector
)
from augmentation import get_domain_augmentation
import torch.nn.functional as F


class Stage1Trainer:
    """Main training loop for Stage 1 CUT-based domain adapter."""
    
    def __init__(self, config_path: str, device: str = 'cuda'):
        """
        Args:
            config_path: Path to YAML config file
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set random seed
        seed = self.config['reproducibility']['seed']
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Create directories
        self.checkpoint_dir = Path(self.config['checkpoint']['save_dir'])
        self.log_dir = Path(self.config['logging']['log_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.writer = SummaryWriter(str(self.log_dir))
        
        # Weights & Biases
        self.use_wandb = self.config['logging'].get('wandb', False)
        if self.use_wandb:
            wandb.init(
                project=self.config['logging'].get('wandb_project', 'Clips-CUT-1'),
                entity=self.config['logging'].get('wandb_entity', 'respinosa'),
                config=self.config,
                name=f"stage1_run_{self.global_step}"
            )
            print(f"[wandb] Initialized: {wandb.run.name}")
        
        # Model
        self.model = CUTModel(self.config).to(self.device)
        
        # Losses
        self.patchnce_loss = PatchNCELoss(
            num_patches=self.config['model']['n_clusters'],
            patch_size=self.config['model']['patch_size'],
            temperature=self.config['training']['temperature'],
        ).to(self.device)
        
        self.identity_loss = IdentityLoss(loss_type='L1').to(self.device)
        self.perceptual_loss = PerceptualLoss(layer='relu5_1').to(self.device)
        self.gradient_loss = GradientMatchingLoss().to(self.device)
        
        # Optimizer
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.Adam(
            trainable_params,
            lr=self.config['training']['lr_g'],
            betas=(0.5, 0.999),
            weight_decay=self.config['training']['weight_decay']
        )
        
        # LR Scheduler
        self.scheduler = self._create_scheduler()
        
        # Scaler for mixed precision
        self.use_mixed_precision = self.config['training']['mixed_precision']
        if self.use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # Diagnostics
        self.mode_collapse_detector = ModeCollapseDetector(window_size=50)
        self.fid_evaluator = FIDEvaluator(device=str(self.device))
        
        # Tracking
        self.global_step = 0
        self.best_fid = float('inf')
        self.epochs_without_improvement = 0
        self.losses_history = []
        
        print(f"[Trainer] Initialized on device: {self.device}")
        print(f"[Trainer] Config: {config_path}")
    
    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler."""
        scheduler_type = self.config['training']['lr_scheduler']
        warmup_epochs = self.config['training']['warmup_epochs']
        total_epochs = self.config['training']['total_epochs']
        
        if scheduler_type == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_epochs, eta_min=1e-6
            )
        elif scheduler_type == 'polynomial':
            scheduler = optim.lr_scheduler.PolynomialLR(
                self.optimizer, total_iters=total_epochs, power=0.9
            )
        elif scheduler_type == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=total_epochs // 4, gamma=0.5
            )
        else:
            scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=1.0)
        
        return scheduler
    
    def _prepare_batch(self, batch: Tuple[torch.Tensor, list]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Separate batch into domain A and B.
        
        Args:
            batch: (images_concat, domain_labels)
        
        Returns:
            (domain_a_batch, domain_b_batch)
        """
        images, domains = batch
        images = images.to(self.device)
        
        # Split by domain
        domain_a_mask = np.array([d == 'A' for d in domains])
        domain_b_mask = np.array([d == 'B' for d in domains])
        
        domain_a = images[domain_a_mask] if domain_a_mask.sum() > 0 else None
        domain_b = images[domain_b_mask] if domain_b_mask.sum() > 0 else None
        
        return domain_a, domain_b
    
    def _compute_losses(self, domain_a: torch.Tensor, domain_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute all losses for one batch.
        
        Args:
            domain_a: Synthetic composite images
            domain_b: Real MACS images
        
        Returns:
            Dict of loss components
        """
        losses = {}
        
        # Forward translations
        # A -> (synthetic domain) -> features
        trans_a, feat_a = self.model(domain_a)
        
        # B -> (real domain) -> features  
        trans_b, feat_b = self.model(domain_b)
        
        # PatchNCE loss: match feature distributions
        patchnce_a_loss, _ = self.patchnce_loss(feat_a, feat_a)  # Self-similarity for anchor
        patchnce_b_loss, _ = self.patchnce_loss(feat_b, feat_b)
        
        losses['patchnce'] = patchnce_a_loss + patchnce_b_loss
        
        # Identity loss: B->B and A->A should be mostly unchanged
        identity_b, _ = self.model(domain_b)  # B->B (same domain)
        identity_loss_bb, _ = self.identity_loss(domain_b, identity_b)
        
        # For domain A, we apply minimal penalty (focus on B consistency)
        identity_loss_aa = torch.tensor(0.0, device=self.device)
        
        losses['identity'] = identity_loss_bb + identity_loss_aa
        
        # Perceptual loss: preserve semantic content
        perc_loss_a, _ = self.perceptual_loss(domain_a, trans_a)
        perc_loss_b, _ = self.perceptual_loss(domain_b, trans_b)
        
        losses['perceptual'] = 0.1 * (perc_loss_a + perc_loss_b)
        
        # Gradient matching: preserve structure
        grad_loss_a, _ = self.gradient_loss(domain_a, trans_a)
        grad_loss_b, _ = self.gradient_loss(domain_b, trans_b)
        
        losses['gradient_match'] = 0.05 * (grad_loss_a + grad_loss_b)
        
        return losses
    
    def _backward_step(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Backward pass with loss weighting.
        
        Args:
            losses: Dict of loss components
        
        Returns:
            Combined loss tensor
        """
        # Weights
        lambda_cut = self.config['training']['lambda_cut']
        lambda_identity = self.config['training']['lambda_identity']
        
        combined_loss = (
            lambda_cut * losses['patchnce'] +
            lambda_identity * losses['identity'] +
            losses['perceptual'] +
            losses['gradient_match']
        )
        
        return combined_loss
    
    def train_epoch(self, train_loader) -> Dict[str, float]:
        """
        Train one epoch.
        
        Args:
            train_loader: DataLoader
        
        Returns:
            Epoch metrics
        """
        self.model.train()
        epoch_losses = {}
        
        pbar = tqdm(train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(pbar):
            domain_a, domain_b = self._prepare_batch(batch)
            
            # Skip if missing domain
            if domain_a is None or domain_b is None:
                continue
            
            # Ensure balanced batch size
            min_size = min(domain_a.size(0), domain_b.size(0))
            domain_a = domain_a[:min_size]
            domain_b = domain_b[:min_size]
            
            self.optimizer.zero_grad()
            
            # Forward + Loss
            if self.use_mixed_precision:
                with torch.cuda.amp.autocast():
                    losses = self._compute_losses(domain_a, domain_b)
                    loss = self._backward_step(losses)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config['diagnostics']['gradient_clip'] > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config['diagnostics']['gradient_clip']
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses = self._compute_losses(domain_a, domain_b)
                loss = self._backward_step(losses)
                loss.backward()
                
                if self.config['diagnostics']['gradient_clip'] > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config['diagnostics']['gradient_clip']
                    )
                
                self.optimizer.step()
            
            # Tracking
            for name, val in losses.items():
                if name not in epoch_losses:
                    epoch_losses[name] = 0.0
                epoch_losses[name] += val.item()
            
            self.losses_history.append(loss.item())
            self.mode_collapse_detector.update(loss.item())
            
            # Log
            if (batch_idx + 1) % self.config['logging']['log_freq'] == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                    
                    log_dict = {'train/loss': loss.item()}
                    for name, val in losses.items():
                        self.writer.add_scalar(f'train/loss_{name}', val.item(), self.global_step)
                        log_dict[f'train/loss_{name}'] = val.item()
                    
                    if self.use_wandb:
                        log_dict['step'] = self.global_step
                        wandb.log(log_dict)
            
            self.global_step += 1
            pbar.update(1)
        
        # Average
        for key in epoch_losses:
            epoch_losses[key] /= len(train_loader)
        
        return epoch_losses
    
    def _check_red_flags(self, domain_a: torch.Tensor, domain_b: torch.Tensor):
        """Check for training pathologies."""
        # Mode collapse
        collapsed, variance = self.mode_collapse_detector.detect_collapse(
            threshold=self.config['diagnostics'].get('warn_mode_collapse_threshold', 0.1)
        )
        if collapsed:
            print(f"[Warning] Possible mode collapse detected! Loss variance: {variance:.6f}")
        
        # Clip disappearance
        if self.config['diagnostics'].get('warn_clip_disappearance', False):
            with torch.no_grad():
                trans_a, _ = self.model(domain_a[:1])
                disappeared, drop_ratio = ClipDisappearanceDetector.detect_disappearance(
                    domain_a[:1], trans_a
                )
            
            if disappeared:
                print(f"[Warning] Clip may be disappearing! Drop ratio: {drop_ratio:.2%}")
        
        # Color shift
        if self.config['diagnostics'].get('warn_color_shift', False):
            with torch.no_grad():
                trans_b, _ = self.model(domain_b[:1])
                collapsed, details = ColorShiftDetector.detect_color_collapse(
                    domain_b[:1], trans_b
                )
            
            if collapsed:
                print(f"[Warning] Color collapse detected!")
                for key, val in details.items():
                    print(f"  {key}: {val:.4f}")
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_fid': self.best_fid,
            'config': self.config,
        }
        
        # Latest checkpoint
        latest_path = self.checkpoint_dir / 'stage1_latest.pt'
        torch.save(checkpoint_data, latest_path)
        
        # Best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'stage1_best.pt'
            torch.save(checkpoint_data, best_path)
            print(f"[Checkpoint] Saved best model (FID: {self.best_fid:.2f}): {best_path}")
        
        # Periodic checkpoints
        if epoch % self.config['checkpoint']['save_freq'] == 0:
            periodic_path = self.checkpoint_dir / f'stage1_epoch_{epoch:03d}.pt'
            torch.save(checkpoint_data, periodic_path)
            print(f"[Checkpoint] Saved epoch {epoch}: {periodic_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_fid = checkpoint['best_fid']
        
        print(f"[Checkpoint] Loaded from {checkpoint_path}")
    
    def evaluate_fid(self, train_dataset_a: DomainADataset, 
                    train_dataset_b: DomainBDataset, 
                    num_samples: int = 1000) -> float:
        """
        Compute FID score on random samples.
        
        Args:
            train_dataset_a: Domain A dataset
            train_dataset_b: Domain B dataset
            num_samples: Number of samples to evaluate
        
        Returns:
            FID score
        """
        self.model.eval()
        
        print(f"[FID Eval] Computing FID with {num_samples} samples...")
        
        # Sample random indices
        num_samples = min(num_samples, len(train_dataset_a) * 10)  # Cap at domain A effective size
        
        real_images = []
        gen_images = []
        
        with torch.no_grad():
            for i in tqdm(range(num_samples), desc="FID sampling"):
                # Random sample from domain A
                idx_a = i % len(train_dataset_a)
                img_a = train_dataset_a[idx_a].unsqueeze(0)
                
                # Translate
                trans_a, _ = self.model(img_a.to(self.device))
                
                gen_images.append(trans_a.cpu())
                
                # Random sample from domain B (if enough samples)
                if i < len(train_dataset_b):
                    idx_b = i if i < len(train_dataset_b) else i % len(train_dataset_b)
                    img_b = train_dataset_b[idx_b].unsqueeze(0)
                    real_images.append(img_b.cpu())
        
        # Compute FID
        real_images = torch.cat(real_images, dim=0)
        gen_images = torch.cat(gen_images, dim=0)
        
        fid = self.fid_evaluator.compute_fid(real_images, gen_images)
        
        print(f"[FID Eval] FID Score: {fid:.2f}")
        
        return fid
    
    def train(self, 
             train_loader,
             dataset_a: DomainADataset,
             dataset_b: DomainBDataset):
        """
        Main training loop.
        
        Args:
            train_loader: DataLoader for training
            dataset_a: Domain A dataset
            dataset_b: Domain B dataset
        """
        total_epochs = self.config['training']['total_epochs']
        patience = self.config['training'].get('patience_epochs', 15)
        
        print(f"\n[Training] Starting Stage 1 training for {total_epochs} epochs")
        print(f"[Training] Device: {self.device}")
        print(f"[Training] Batch size: {self.config['training']['batch_size']}")
        
        for epoch in range(total_epochs):
            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1}/{total_epochs}")
            print(f"{'='*80}")
            
            # Train
            epoch_losses = self.train_epoch(train_loader)
            self.scheduler.step()
            
            # Log epoch metrics
            epoch_log_dict = {}
            for loss_name, loss_val in epoch_losses.items():
                self.writer.add_scalar(f'epoch/{loss_name}', loss_val, epoch)
                epoch_log_dict[f'epoch/{loss_name}'] = loss_val
            
            if self.use_wandb:
                epoch_log_dict['epoch'] = epoch
                wandb.log(epoch_log_dict)
            
            # Evaluate FID periodically
            if (epoch + 1) % self.config['training'].get('fid_eval_epoch', 5) == 0:
                fid = self.evaluate_fid(dataset_a, dataset_b, 
                                       num_samples=self.config['training'].get('fid_num_samples', 1000))
                
                self.writer.add_scalar('eval/fid', fid, epoch)
                
                if self.use_wandb:
                    wandb.log({'eval/fid': fid, 'epoch': epoch})
                
                # Check if improved
                if fid < self.best_fid:
                    self.best_fid = fid
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(epoch, is_best=True)
                else:
                    self.epochs_without_improvement += 1
                
                # Early stopping
                if self.epochs_without_improvement >= patience:
                    print(f"\n[Training] Early stopping: No FID improvement for {patience} epochs")
                    print(f"[Training] Best FID: {self.best_fid:.2f}")
                    self.save_checkpoint(epoch)
                    break
            else:
                # Regular checkpoint
                self.save_checkpoint(epoch)
            
            # Print summary
            loss_str = " | ".join([f"{k}: {v:.4f}" for k, v in epoch_losses.items()])
            print(f"Epoch {epoch+1} losses: {loss_str}")
        
        print(f"\n[Training] Completed!")
        print(f"[Training] Best model saved to: {self.checkpoint_dir / 'stage1_best.pt'}")
        
        self.writer.close()
        
        if self.use_wandb:
            wandb.finish()


def preprocess_macs_dataset(config: dict, force: bool = False):
    """Preprocess MACS dataset if needed."""
    output_dir = config['dataset']['domain_b_processed']
    
    if Path(output_dir).exists() and not force:
        print(f"[MACS] Using existing processed dataset at {output_dir}")
        return
    
    print("[MACS] Starting preprocessing...")
    
    preprocessor = MACSPreprocessor(
        input_dir=config['dataset']['domain_b_dir'],
        output_dir=output_dir,
        target_size=config['dataset']['image_size'],
        phash_threshold=config['dataset']['phash_threshold']
    )
    
    stats = preprocessor.deduplicate_and_resize(verbose=True)
    
    # Save stats
    stats_path = Path(output_dir) / 'preprocessing_stats.json'
    import json
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"[MACS] Preprocessing complete. Stats saved to {stats_path}")


def main():
    parser = argparse.ArgumentParser(description='Stage 1 CUT Training')
    parser.add_argument('config_path', type=str, help='Path to YAML config')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--preprocess-macs', action='store_true', help='Preprocess MACS dataset')
    parser.add_argument('--load-checkpoint', type=str, default=None, help='Load from checkpoint')
    
    args = parser.parse_args()
    
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Preprocess MACS if needed
    if args.preprocess_macs:
        preprocess_macs_dataset(config, force=True)
    
    # Create dataloaders    # Log to wandb if enabled
    if config['logging'].get('wandb', False):
        print(f"[Main] wandb is enabled. Logging to project '{config['logging'].get('wandb_project')}'")
        print("[Main] Creating dataloaders...")
    train_loader, (dataset_a, dataset_b) = create_cut_dataloaders(
        config,
        domain_a_dir=config['dataset']['domain_a_dir'],
        domain_b_dir=config['dataset']['domain_b_processed']
    )
    
    # Create trainer
    trainer = Stage1Trainer(args.config_path, device=args.device)
    
    # Load checkpoint if provided
    if args.load_checkpoint:
        trainer.load_checkpoint(args.load_checkpoint)
    
    # Train
    trainer.train(train_loader, dataset_a, dataset_b)


if __name__ == '__main__':
    main()
