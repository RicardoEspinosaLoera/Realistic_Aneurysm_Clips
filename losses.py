"""
Loss functions for Stage 1 CUT training.

- PatchNCE: Contrastive loss on random patches
- IdentityLoss: Preserve appearance when domain is same
- GradientMatchingLoss: Auxiliary regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional


class PatchNCELoss(nn.Module):
    """
    Patch-based contrastive loss (CUT criterion).
    
    Maximizes mutual information between source and translated patches
    using a contrastive learning approach on a set of learned prototypes.
    """
    
    def __init__(self, 
                 num_patches: int = 256,
                 patch_size: int = 5,
                 temperature: float = 0.07,
                 use_cosine_similarity: bool = True):
        """
        Args:
            num_patches: Number of prototype patches (dimensionality of prototype bank)
            patch_size: Spatial size of patches (5x5, 7x7, etc.)
            temperature: Temperature for softmax scaling
            use_cosine_similarity: Use cosine distance instead of L2
        """
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.temperature = temperature
        self.use_cosine_similarity = use_cosine_similarity
        
        # Register buffers for prototype bank (queue)
        self.register_buffer('prototype_bank', torch.randn(num_patches, 256))
        self.prototype_bank = nn.functional.normalize(self.prototype_bank, dim=1)
    
    def forward(self, 
                source_features: torch.Tensor,  # (B, C, H, W) from encoder
                translated_features: torch.Tensor,  # (B, C, H, W) from encoder
                source_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Compute PatchNCE loss.
        
        Args:
            source_features: Feature maps from real (source) domain
            translated_features: Feature maps from translated domain
            source_mask: Optional mask to exclude invalid regions
        
        Returns:
            (loss, metrics_dict)
        """
        B, C, H, W = source_features.shape
        
        # Sample random patches from both
        num_samples = min(64, H * W // 4)  # Adaptive sampling
        patch_ids = np.random.choice(H * W, num_samples, replace=False)
        
        # Extract patches
        src_patches = self._extract_patches(source_features, patch_ids, H, W)  # (N, C)
        trans_patches = self._extract_patches(translated_features, patch_ids, H, W)  # (N, C)
        
        # Normalize features
        src_patches = F.normalize(src_patches, dim=1)
        trans_patches = F.normalize(trans_patches, dim=1)
        
        # Compute logits: (N, num_patches)
        logits = torch.mm(trans_patches, self.prototype_bank.t()) / self.temperature
        
        # Positive: source features as groundtruth
        # Compute similarity between trans and src
        pos_sim = (trans_patches * src_patches).sum(dim=1, keepdim=True) / self.temperature  # (N, 1)
        
        # Combine: positive + negative (from bank)
        # This is a form of "simclr-style" contrastive loss
        logits_combined = torch.cat([pos_sim, logits], dim=1)  # (N, num_patches+1)
        
        # Target: first index (positive)
        targets = torch.zeros(logits_combined.size(0), dtype=torch.long, device=logits_combined.device)
        
        # Cross-entropy loss
        loss = F.cross_entropy(logits_combined, targets, reduction='mean')
        
        # Update prototype bank (momentum update)
        with torch.no_grad():
            self.prototype_bank.copy_(
                0.99 * self.prototype_bank + 0.01 * trans_patches.mean(dim=0, keepdim=True)
            )
        
        # Metrics
        metrics = {
            'patchnce/loss': loss.item(),
            'patchnce/mean_src_norm': src_patches.norm(dim=1).mean().item(),
            'patchnce/mean_trans_norm': trans_patches.norm(dim=1).mean().item(),
            'patchnce/contrastive_acc': (logits.argmax(dim=1) == (num_samples - 1)).float().mean().item(),
        }
        
        return loss, metrics
    
    def _extract_patches(self, features: torch.Tensor, patch_ids: np.ndarray, 
                        H: int, W: int) -> torch.Tensor:
        """Extract patches from feature maps."""
        B, C, _, _ = features.shape
        
        # Convert 1D patch IDs to 2D coordinates
        y_coords = patch_ids // W
        x_coords = patch_ids % W
        
        # Gather features using advanced indexing
        patches = features[:, :, y_coords, x_coords]  # (B, C, N)
        patches = patches.permute(0, 2, 1).contiguous()  # (B, N, C)
        patches = patches.view(-1, C)  # (B*N, C)
        
        return patches


class IdentityLoss(nn.Module):
    """
    Identity preservation loss: translated_same_domain should match input.
    
    When translating from domain B -> B (or A -> A), output should be nearly identical.
    This encourages the model to only modify necessary appearance aspects.
    """
    
    def __init__(self, loss_type: str = 'L1'):
        """
        Args:
            loss_type: 'L1' or 'L2'
        """
        super().__init__()
        self.loss_type = loss_type
        if loss_type == 'L1':
            self.criterion = nn.L1Loss()
        elif loss_type == 'L2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, real: torch.Tensor, identity: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            real: Real image (unchanged from input)
            identity: Output of translator when input is already target domain
        
        Returns:
            (loss, metrics_dict)
        """
        loss = self.criterion(real, identity)
        
        metrics = {
            'identity/loss': loss.item(),
            'identity/mean_l2_error': F.mse_loss(real, identity).item(),
        }
        
        return loss, metrics


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG19 features.
    
    Encourages semantic similarity rather than pixel-perfect matches.
    Important for handling texture variations in real OR footage.
    """
    
    def __init__(self, layer: str = 'relu5_1'):
        """
        Args:
            layer: Which layer to extract features from
        """
        super().__init__()
        
        # Use pretrained VGG19
        from torchvision import models
        vgg = models.vgg19(pretrained=True)
        
        # Extract up to specified layer
        layer_idx = {
            'relu3_1': 15,
            'relu4_1': 22,
            'relu5_1': 31,
        }.get(layer, 31)
        
        self.features = nn.Sequential(*list(vgg.features.children())[:layer_idx])
        
        # Freeze parameters
        for param in self.features.parameters():
            param.requires_grad = False
        
        self.features.eval()
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x1, x2: Input images to compare
        
        Returns:
            (loss, metrics_dict)
        """
        with torch.no_grad():
            feat1 = self.features(x1)
            feat2 = self.features(x2)
        
        loss = F.mse_loss(feat1, feat2)
        
        metrics = {
            'perceptual/loss': loss.item(),
        }
        
        return loss, metrics


class GradientMatchingLoss(nn.Module):
    """
    Regularization: match gradients (edges) between source and translated.
    
    Helps preserve geometric structure of the clip while changing appearance.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, source: torch.Tensor, translated: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            source: Source image
            translated: Translated image
        
        Returns:
            (loss, metrics_dict)
        """
        # Compute gradients
        src_grad_x = source[:, :, :, :-1] - source[:, :, :, 1:]
        src_grad_y = source[:, :, :-1, :] - source[:, :, 1:, :]
        
        trans_grad_x = translated[:, :, :, :-1] - translated[:, :, :, 1:]
        trans_grad_y = translated[:, :, :-1, :] - translated[:, :, 1:, :]
        
        # L1 loss on gradients
        loss = F.l1_loss(src_grad_x, trans_grad_x) + F.l1_loss(src_grad_y, trans_grad_y)
        
        metrics = {
            'gradient_match/loss': loss.item(),
        }
        
        return loss, metrics


class TotalVariationLoss(nn.Module):
    """
    Total variation loss: penalize high-frequency noise.
    
    Useful for preventing checkerboard artifacts and spurious textures.
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
    
    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            img: Image tensor (B, C, H, W)
        
        Returns:
            (loss, metrics_dict)
        """
        diff_x = img[:, :, :, :-1] - img[:, :, :, 1:]
        diff_y = img[:, :, :-1, :] - img[:, :, 1:, :]
        
        loss = (diff_x.abs().mean() + diff_y.abs().mean()) * self.weight
        
        metrics = {
            'tv/loss': loss.item(),
        }
        
        return loss, metrics


def compute_combined_loss(losses_dict: Dict[str, torch.Tensor], 
                         weights_dict: Dict[str, float]) -> Tuple[torch.Tensor, Dict]:
    """
    Combine multiple losses with specified weights.
    
    Args:
        losses_dict: Dict of loss_name -> loss_value
        weights_dict: Dict of loss_name -> weight
    
    Returns:
        (combined_loss, metrics_dict)
    """
    total_loss = 0.0
    metrics = {}
    
    for name, loss in losses_dict.items():
        weight = weights_dict.get(name, 1.0)
        total_loss = total_loss + weight * loss
        metrics[f'{name}_weighted'] = (weight * loss).item()
    
    metrics['total_loss'] = total_loss.item()
    
    return total_loss, metrics
