"""
CUT Model Architecture for Stage 1.

Uses GastroNet-5M DINO (surgical domain) as encoder backbone.
Lightweight decoder for efficient appearance translation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import timm
import math


class DINOEncoder(nn.Module):
    """
    DINO ViT encoder (surgical domain pretrained via GastroNet-5M).
    
    Extracts multi-scale surgical appearance features.
    """
    
    def __init__(self, 
                 model_name: str = 'dino_vits8',
                 pretrained: bool = True,
                 frozen_blocks: int = -1):
        """
        Args:
            model_name: 'dino_vits8' or 'dino_vitb8'
            pretrained: Load pretrained weights
            frozen_blocks: Number of blocks to freeze from start (negative = unfreeze all)
        """
        super().__init__()
        
        # Load DINO model via timm
        self.dino = timm.create_model(model_name, pretrained=pretrained)
        
        # Get output dimension
        if 's8' in model_name:
            self.output_dim = 384
            self.num_blocks = 12
        elif 'b8' in model_name:
            self.output_dim = 768
            self.num_blocks = 12
        else:
            raise ValueError(f"Unknown DINO model: {model_name}")
        
        # Freeze specified blocks
        if frozen_blocks > 0:
            for i in range(frozen_blocks):
                for param in self.dino.blocks[i].parameters():
                    param.requires_grad = False
        
        self.model_name = model_name
        self.patch_size = 8  # DINO patch size
    
    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        """
        Args:
            x: Input image (B, 3, H, W), H/W should be multiple of 8
            return_intermediate: If True, return all block outputs
        
        Returns:
            features: (B, output_dim, H/8, W/8) or list of intermediate features
        """
        B, C, H, W = x.shape
        
        # Embed patches
        x = self.dino.patch_embed(x)
        
        # Add class token
        x = torch.cat([self.dino.cls_token.expand(B, -1, -1), x], dim=1)
        
        # Add position embedding
        x = x + self.dino.pos_embed
        x = self.dino.pos_drop(x)
        
        # Store intermediate outputs if needed
        intermediate_outputs = []
        
        # Process through blocks
        for i, block in enumerate(self.dino.blocks):
            x = block(x)
            if return_intermediate:
                intermediate_outputs.append(x)
        
        # Apply norm
        x = self.dino.norm(x)
        
        if return_intermediate:
            return intermediate_outputs
        
        # Remove class token and reshape to spatial
        x = x[:, 1:, :]  # (B, num_patches, dim)
        
        # Reshape to image format
        num_patches = (H // self.patch_size) * (W // self.patch_size)
        x = x[:, :num_patches, :].reshape(B, H // self.patch_size, W // self.patch_size, self.output_dim)
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, dim, H/8, W/8)
        
        return x


class AdaptiveInstanceNormDecoder(nn.Module):
    """
    Lightweight decoder using AdaIN (Adaptive Instance Normalization).
    
    Maps DINO features -> spatial reconstructions with appearance preservation.
    """
    
    def __init__(self, 
                 input_dim: int = 384,
                 bottleneck_dim: int = 256,
                 output_channels: int = 3,
                 n_downsample: int = 2):
        """
        Args:
            input_dim: Input feature dimension (from DINO)
            bottleneck_dim: Intermediate dimension
            output_channels: Output image channels (3 for RGB)
            n_downsample: Number of downsampling operations in encoder (to match decoder)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck_dim
        
        # Initial projection
        self.proj = nn.Conv2d(input_dim, bottleneck_dim, kernel_size=3, padding=1)
        
        # Upsampling blocks
        self.upsample_blocks = nn.ModuleList()
        curr_dim = bottleneck_dim
        
        for i in range(n_downsample):
            self.upsample_blocks.append(nn.Sequential(
                nn.ConvTranspose2d(curr_dim, curr_dim // 2, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(curr_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(curr_dim // 2, curr_dim // 2, kernel_size=3, padding=1),
                nn.InstanceNorm2d(curr_dim // 2),
            ))
            curr_dim = curr_dim // 2
        
        # Final output layer
        self.output = nn.Sequential(
            nn.Conv2d(curr_dim, output_channels, kernel_size=7, padding=3),
            nn.Tanh()  # Output in [-1, 1] range
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: DINO features (B, input_dim, H/8, W/8)
        
        Returns:
            output: Reconstructed image (B, 3, H, W)
        """
        x = self.proj(x)
        
        for block in self.upsample_blocks:
            x = block(x)
        
        x = self.output(x)
        
        return x


class SimpleUpsampleDecoder(nn.Module):
    """
    Simpler alternative to AdaIN decoder (lower VRAM, but potentially less quality).
    """
    
    def __init__(self, 
                 input_dim: int = 384,
                 output_channels: int = 3):
        """
        Args:
            input_dim: Input feature dimension
            output_channels: Output image channels
        """
        super().__init__()
        
        self.upsample = nn.Sequential(
            nn.Conv2d(input_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, output_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)


class CUTGenerator(nn.Module):
    """
    Full CUT generator: DINO encoder + lightweight decoder.
    
    Maps source domain images to target domain appearance.
    """
    
    def __init__(self, config: dict):
        """
        Args:
            config: Configuration dict with model settings
        """
        super().__init__()
        
        model_cfg = config['model']
        
        # Encoder
        self.encoder = DINOEncoder(
            model_name=model_cfg.get('encoder_type', 'dino_vits8'),
            pretrained=model_cfg.get('encoder_pretrained', True),
            frozen_blocks=model_cfg.get('encoder_frozen_blocks', -1)
        )
        
        # Decoder
        decoder_type = model_cfg.get('decoder', 'adaptive_instance_norm')
        if decoder_type == 'adaptive_instance_norm':
            self.decoder = AdaptiveInstanceNormDecoder(
                input_dim=self.encoder.output_dim,
                bottleneck_dim=model_cfg.get('bottleneck_dim', 256),
                output_channels=3,
                n_downsample=model_cfg.get('n_downsample', 2)
            )
        elif decoder_type == 'simple_upsample':
            self.decoder = SimpleUpsampleDecoder(
                input_dim=self.encoder.output_dim,
                output_channels=3
            )
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input image (B, 3, H, W)
        
        Returns:
            (output_image, features) where features are encoder outputs
        """
        features = self.encoder(x)  # (B, dim, H/8, W/8)
        output = self.decoder(features)  # (B, 3, H, W)
        
        return output, features
    
    def get_encoder_features(self, x: torch.Tensor, layer: int = -1) -> torch.Tensor:
        """Get features at a specific layer for loss computation."""
        return self.encoder(x)


class CUTModel(nn.Module):
    """
    Complete CUT model for bidirectional translation.
    
    In Stage 1, we only use source->target (A->B).
    Identity mapping (B->B) is handled via same model.
    """
    
    def __init__(self, config: dict):
        """
        Args:
            config: Configuration dict
        """
        super().__init__()
        
        self.generator = CUTGenerator(config)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.generator.parameters())
        trainable_params = sum(p.numel() for p in self.generator.parameters() if p.requires_grad)
        
        print(f"[CUTModel] Total params: {total_params:,}")
        print(f"[CUTModel] Trainable params: {trainable_params:,}")
    
    def forward(self, source: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass: translate source to target appearance.
        
        Args:
            source: Source image (B, 3, H, W)
        
        Returns:
            (translated, outputs_dict) where outputs_dict contains various outputs
        """
        translated, features = self.generator(source)
        
        outputs = {
            'translated': translated,
            'features': features,
        }
        
        return translated, outputs
    
    def translate(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method for simple translation."""
        translated, _ = self.forward(x)
        return translated


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model(config: dict) -> torch.nn.Module:
    """Factory function to create CUT model."""
    return CUTModel(config)
