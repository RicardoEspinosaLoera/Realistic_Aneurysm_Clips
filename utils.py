"""
Utilities for Stage 1: MACS filtering, deduplication, and evaluation metrics.

- Deduplication via pHash (Perceptual Hash)
- Resizing and preprocessing
- FID (Fréchet Inception Distance) computation
- Clip disappearance detection
- Color shift detection
"""

import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path
import imagehash
from collections import defaultdict
from typing import List, Set, Tuple, Dict, Optional
import cv2
from tqdm import tqdm
import json
from scipy.stats import entropy


class MACSPreprocessor:
    """
    Preprocess MACS Type-Y dataset:
    1. Load frames from raw directory
    2. Deduplicate using pHash
    3. Resize to target size
    4. Save deduplicated frames to output directory
    """
    
    def __init__(self, 
                 input_dir: str, 
                 output_dir: str,
                 target_size: int = 512,
                 phash_threshold: int = 8):
        """
        Args:
            input_dir: Directory containing raw MACS frames
            output_dir: Where to save deduplicated frames
            target_size: Resize target (target_size x target_size)
            phash_threshold: Max Hamming distance for duplicates (8 recommended)
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_size = target_size
        self.phash_threshold = phash_threshold
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def compute_phash(self, img_path: Path) -> Optional[imagehash.ImageHash]:
        """Compute perceptual hash of image."""
        try:
            img = Image.open(img_path).convert('RGB')
            return imagehash.phash(img, hash_size=8)
        except Exception as e:
            print(f"[Error] Failed to hash {img_path}: {e}")
            return None
    
    def deduplicate_and_resize(self, 
                              extensions: List[str] = ['png', 'jpg', 'jpeg'],
                              verbose: bool = True) -> Dict:
        """
        Load, deduplicate, and resize MACS frames.
        
        Returns:
            stats dict with counts
        """
        # Find all images
        image_paths = []
        for ext in extensions:
            image_paths.extend(self.input_dir.glob(f'*.{ext}'))
            image_paths.extend(self.input_dir.glob(f'*.{ext.upper()}'))
        
        image_paths = sorted(list(set(image_paths)))
        
        if len(image_paths) == 0:
            print(f"[Warning] No images found in {self.input_dir}")
            return {'total': 0, 'kept': 0, 'duplicates': 0}
        
        if verbose:
            print(f"[MACS] Found {len(image_paths)} images, starting deduplication...")
        
        # Build hash index
        hash_to_paths = defaultdict(list)
        hash_list = []
        
        for path in tqdm(image_paths, desc="Computing pHashes"):
            phash = self.compute_phash(path)
            if phash is not None:
                hash_list.append((path, phash))
                hash_to_paths[str(phash)].append(path)
        
        # Find clusters (images close in hash space)
        visited = set()
        clusters = []
        kept_paths = []
        
        for i, (path_i, hash_i) in enumerate(tqdm(hash_list, desc="Deduplicating")):
            if str(hash_i) in visited:
                continue
            
            # Find all similar hashes
            cluster = [path_i]
            visited.add(str(hash_i))
            
            for j, (path_j, hash_j) in enumerate(hash_list[i+1:], start=i+1):
                if str(hash_j) in visited:
                    continue
                
                # Compute Hamming distance
                distance = hash_i - hash_j
                if distance <= self.phash_threshold:
                    cluster.append(path_j)
                    visited.add(str(hash_j))
            
            # Keep first image in cluster
            clusters.append(cluster)
            kept_paths.append(path_i)
        
        # Resize and save kept images
        output_paths = []
        for src_path in tqdm(kept_paths, desc="Resizing and saving"):
            try:
                img = Image.open(src_path).convert('RGB')
                
                # Resize (maintain aspect ratio, pad if needed)
                img.thumbnail((self.target_size, self.target_size), Image.BILINEAR)
                
                # Pad to square
                if img.size != (self.target_size, self.target_size):
                    canvas = Image.new('RGB', (self.target_size, self.target_size), (0, 0, 0))
                    offset_x = (self.target_size - img.size[0]) // 2
                    offset_y = (self.target_size - img.size[1]) // 2
                    canvas.paste(img, (offset_x, offset_y))
                    img = canvas
                
                # Save
                output_name = f"{src_path.stem}_dedup.png"
                output_path = self.output_dir / output_name
                img.save(output_path)
                output_paths.append(output_path)
                
            except Exception as e:
                print(f"[Error] Failed to process {src_path}: {e}")
        
        stats = {
            'total_input': len(image_paths),
            'kept_after_dedup': len(kept_paths),
            'duplicates_removed': len(image_paths) - len(kept_paths),
            'output_dir': str(self.output_dir),
        }
        
        if verbose:
            print(f"[MACS] Deduplication complete:")
            print(f"  Input: {stats['total_input']}")
            print(f"  Kept: {stats['kept_after_dedup']}")
            print(f"  Removed as duplicates: {stats['duplicates_removed']}")
            print(f"  Ratio: {stats['kept_after_dedup'] / max(stats['total_input'], 1):.2%}")
        
        return stats


class FIDEvaluator:
    """
    Compute Fréchet Inception Distance (FID) for domain translation quality.
    
    FID uses features from pretrained Inception-v3 to compare distributions.
    Lower FID = better translation quality.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Args:
            device: 'cuda' or 'cpu'
        """
        self.device = device
        
        # Load Inception-v3 (pretrained on ImageNet)
        from torchvision.models import inception_v3
        self.inception = inception_v3(pretrained=True, transform_input=False)
        self.inception.fc = nn.Identity()  # Remove classification head
        self.inception.to(device)
        self.inception.eval()
        
        # Mean and std for normalization (ImageNet)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    
    def extract_features(self, images: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """
        Extract Inception features from images.
        
        Args:
            images: Tensor of shape (N, 3, H, W) in range [-1, 1] or [0, 1]
            batch_size: Batch size for processing
        
        Returns:
            Features array of shape (N, 2048)
        """
        features = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size].to(self.device)
                
                # Normalize if needed (images from model are in [-1, 1])
                if batch.min() < 0:  # [-1, 1] range
                    batch = (batch + 1) / 2
                
                # Inception expects [0, 1] range
                batch = (batch - self.mean) / self.std
                
                # Extract features
                feat = self.inception(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute_fid(self, real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
        """
        Compute FID between real and generated image distributions.
        
        Args:
            real_images: Real images (N, 3, H, W)
            generated_images: Generated images (M, 3, H, W)
        
        Returns:
            FID score
        """
        # Extract features
        real_features = self.extract_features(real_images)
        gen_features = self.extract_features(generated_images)
        
        # Compute Gaussian fits
        real_mean = np.mean(real_features, axis=0)
        real_cov = np.cov(real_features.T)
        
        gen_mean = np.mean(gen_features, axis=0)
        gen_cov = np.cov(gen_features.T)
        
        # FID calculation
        diff_mean = np.sum((real_mean - gen_mean) ** 2)
        
        # Matrix square root
        eigvals, eigvecs = np.linalg.eigh(real_cov @ gen_cov)
        eigvals = np.maximum(eigvals, 0)
        sqrt_eigvals = np.sqrt(eigvals)
        sqrt_product = eigvecs @ np.diag(sqrt_eigvals) @ eigvecs.T
        
        trace = np.trace(real_cov + gen_cov - 2 * sqrt_product)
        fid = diff_mean + trace
        
        return float(fid)


class ClipDisappearanceDetector:
    """
    Detect if the clip is disappearing in translated images.
    
    Red flag: translated image high-frequency content is uniformly low
    where clip was present in source.
    """
    
    @staticmethod
    def compute_clip_presence(image: torch.Tensor, 
                             clip_mask: Optional[torch.Tensor] = None,
                             threshold: float = 0.1) -> float:
        """
        Estimate presence of metallic clip (high frequency content).
        
        Args:
            image: Image tensor (1, 3, H, W) in [-1, 1] range
            clip_mask: Optional binary mask of clip region
            threshold: Threshold for "presence" detection
        
        Returns:
            presence_score in [0, 1]
        """
        # Compute Laplacian (high-frequency content)
        gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
        
        # Normalize
        gray = (gray + 1) / 2  # [-1, 1] -> [0, 1]
        
        # Laplacian filter
        laplacian_kernel = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ], dtype=torch.float32, device=image.device).unsqueeze(0).unsqueeze(0)
        
        high_freq = torch.abs(torch.nn.functional.conv2d(
            gray.unsqueeze(0), laplacian_kernel, padding=1
        ))
        
        # Apply mask if provided
        if clip_mask is not None:
            clip_mask = clip_mask.float()
            high_freq_in_mask = (high_freq * clip_mask).sum() / (clip_mask.sum() + 1e-6)
        else:
            high_freq_in_mask = high_freq.mean()
        
        return float(high_freq_in_mask)
    
    @staticmethod
    def detect_disappearance(source: torch.Tensor, 
                            translated: torch.Tensor,
                            clip_mask: Optional[torch.Tensor] = None) -> Tuple[bool, float]:
        """
        Detect if clip disappeared (high-freq content dropped significantly).
        
        Args:
            source: Source image
            translated: Translated image
            clip_mask: Optional clip mask
        
        Returns:
            (disappeared, drop_ratio)
        """
        src_presence = ClipDisappearanceDetector.compute_clip_presence(source, clip_mask)
        trans_presence = ClipDisappearanceDetector.compute_clip_presence(translated, clip_mask)
        
        drop_ratio = 1.0 - (trans_presence / (src_presence + 1e-6))
        
        # Flag if presence dropped by >50%
        disappeared = drop_ratio > 0.5
        
        return disappeared, float(drop_ratio)


class ColorShiftDetector:
    """
    Detect abnormal color shifts (red flag for mode collapse or unrealistic translations).
    """
    
    @staticmethod
    def compute_color_entropy(image: torch.Tensor) -> Tuple[float, float, float]:
        """
        Compute color entropy (measure of color diversity).
        
        Args:
            image: Image tensor (B, 3, H, W)
        
        Returns:
            (r_entropy, g_entropy, b_entropy)
        """
        channels = []
        for c in range(3):
            channel = image[:, c].cpu().numpy().flatten()
            # Histogram
            hist, _ = np.histogram(channel, bins=256, range=(-1, 1))
            hist = hist / (hist.sum() + 1e-6)
            channel_entropy = entropy(hist + 1e-6)
            channels.append(float(channel_entropy))
        
        return tuple(channels)
    
    @staticmethod
    def detect_color_collapse(source: torch.Tensor, 
                             translated: torch.Tensor,
                             entropy_threshold: float = 1.0) -> Tuple[bool, Dict]:
        """
        Detect if colors have collapsed (low entropy = uniform color = bad).
        
        Args:
            source: Source image
            translated: Translated image
            entropy_threshold: Threshold for abnormally low entropy
        
        Returns:
            (collapsed, details_dict)
        """
        src_entropy = ColorShiftDetector.compute_color_entropy(source)
        trans_entropy = ColorShiftDetector.compute_color_entropy(translated)
        
        details = {
            'src_r_entropy': src_entropy[0],
            'src_g_entropy': src_entropy[1],
            'src_b_entropy': src_entropy[2],
            'trans_r_entropy': trans_entropy[0],
            'trans_g_entropy': trans_entropy[1],
            'trans_b_entropy': trans_entropy[2],
        }
        
        # Flag if any channel entropy dropped by >50%
        collapsed = any(
            trans_entropy[i] < entropy_threshold or 
            trans_entropy[i] < src_entropy[i] * 0.5
            for i in range(3)
        )
        
        return collapsed, details


class ModeCollapseDetector:
    """
    Detect mode collapse via loss variance monitoring.
    """
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.loss_history = []
    
    def update(self, loss: float):
        """Add loss to history."""
        self.loss_history.append(loss)
        if len(self.loss_history) > self.window_size * 10:
            self.loss_history.pop(0)
    
    def detect_collapse(self, threshold: float = 0.01) -> Tuple[bool, float]:
        """
        Detect if loss variance is abnormally low (mode collapse).
        
        Args:
            threshold: Variance threshold below which we flag collapse
        
        Returns:
            (collapsed, variance)
        """
        if len(self.loss_history) < self.window_size:
            return False, 0.0
        
        recent_losses = self.loss_history[-self.window_size:]
        variance = float(np.var(recent_losses))
        
        collapsed = variance < threshold
        return collapsed, variance
