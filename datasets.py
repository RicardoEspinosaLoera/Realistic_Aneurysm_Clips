"""
Dataset classes for Stage 1 CUT training.

DomainADataset: Synthetic composite clips (small, heavily augmented, cycles)
DomainBDataset: MACS OR frames (large, light augmentation)
CUTPairedLoader: Joint loader that balances domain A cycling with domain B
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
from PIL import Image
from pathlib import Path
import random
from typing import Optional, Tuple, List
from augmentation import get_domain_augmentation


class DomainADataset(Dataset):
    """
    Synthetic composite clips dataset.
    
    Small dataset (~50 frames) with aggressive augmentation applied
    at every batch query (on-the-fly multiplication).
    """
    
    def __init__(self, root_dir: str, config: dict, num_augmentations: int = 8):
        """
        Args:
            root_dir: Directory containing X_*.png files
            config: Config dict with augmentation settings
            num_augmentations: How many augmented versions per image per epoch
        """
        self.root_dir = Path(root_dir)
        self.config = config
        self.num_augmentations = num_augmentations
        
        # Find all images (X_*.png pattern)
        self.image_paths = sorted([
            p for p in self.root_dir.glob('*X*.png') 
            if os.path.isfile(p)
        ])
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root_dir} matching *X*.png pattern")
        
        self.augmentation = get_domain_augmentation('A', config)
        print(f"[DomainA] Found {len(self.image_paths)} synthetic composite images")
    
    def __len__(self) -> int:
        """Return effective dataset size with augmentation multiplier."""
        return len(self.image_paths) * self.num_augmentations
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get image with on-the-fly augmentation."""
        # Cycle back to actual image indices
        base_idx = idx % len(self.image_paths)
        img_path = self.image_paths[base_idx]
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize((self.config['dataset']['image_size'], 
                         self.config['dataset']['image_size']), 
                        Image.BILINEAR)
        
        # Apply augmentation (different every time due to randomness)
        augmented = self.augmentation(img)
        
        return augmented


class DomainBDataset(Dataset):
    """
    Real surgical (MACS) dataset.
    
    Large, deduplicated dataset with light augmentation.
    """
    
    def __init__(self, root_dir: str, config: dict):
        """
        Args:
            root_dir: Directory containing preprocessed MACS frames
            config: Config dict with settings
        """
        self.root_dir = Path(root_dir)
        self.config = config
        
        # Find all images (any common format)
        self.image_paths = sorted([
            p for p in self.root_dir.glob('*.png')
        ] + [
            p for p in self.root_dir.glob('*.jpg')
        ])
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root_dir}")
        
        # Optionally downsample if target size specified
        target_size = config['dataset']['domain_b_target_size']
        if target_size is not None and len(self.image_paths) > target_size:
            self.image_paths = random.sample(self.image_paths, target_size)
        
        self.augmentation = get_domain_augmentation('B', config)
        print(f"[DomainB] Found {len(self.image_paths)} MACS frames")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get MACS image with light augmentation."""
        img_path = self.image_paths[idx]
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize((self.config['dataset']['image_size'], 
                         self.config['dataset']['image_size']), 
                        Image.BILINEAR)
        
        augmented = self.augmentation(img)
        return augmented


class CUTBalancedSampler(Sampler):
    """
    Custom sampler that alternates domain A and B batches.
    
    Ensures domain A cycles properly (small -> repeated sampling)
    while balancing with domain B (large dataset).
    """
    
    def __init__(self, 
                 dataset_a: DomainADataset, 
                 dataset_b: DomainBDataset,
                 batch_size: int,
                 shuffle_b: bool = True):
        """
        Args:
            dataset_a: Domain A dataset
            dataset_b: Domain B dataset
            batch_size: Batch size per domain
            shuffle_b: Whether to shuffle domain B indices
        """
        self.dataset_a = dataset_a
        self.dataset_b = dataset_b
        self.batch_size = batch_size
        self.shuffle_b = shuffle_b
        
        # Make domain B indices cyclic
        self.b_indices = list(range(len(dataset_b)))
        if self.shuffle_b:
            random.shuffle(self.b_indices)
    
    def __iter__(self):
        """Yield alternating batches from A and B."""
        # Shuffle domain A indices
        a_indices = list(range(len(self.dataset_a)))
        random.shuffle(a_indices)
        
        # Create batches
        batches = []
        
        # Cycle domain A to match domain B size
        num_cycles = max(1, len(self.dataset_b) // len(self.dataset_a) + 1)
        a_indices_cycled = (a_indices * num_cycles)[:len(self.dataset_b)]
        
        # Shuffle B indices
        b_indices = self.b_indices.copy()
        if self.shuffle_b:
            random.shuffle(b_indices)
        
        # Interleave A and B
        for i in range(0, len(b_indices), self.batch_size):
            a_start = i
            a_end = min(i + self.batch_size, len(a_indices_cycled))
            b_start = i
            b_end = min(i + self.batch_size, len(b_indices))
            
            batch = a_indices_cycled[a_start:a_end] + \
                    [b + len(self.dataset_a) for b in b_indices[b_start:b_end]]
            batches.append(batch)
        
        # Shuffle batch order
        random.shuffle(batches)
        
        for batch in batches:
            for idx in batch:
                yield idx
    
    def __len__(self) -> int:
        return len(self.dataset_b)


class CUTJointDataset(Dataset):
    """
    Concatenated view of domain A and B for the sampler.
    """
    
    def __init__(self, dataset_a: DomainADataset, dataset_b: DomainBDataset):
        self.dataset_a = dataset_a
        self.dataset_b = dataset_b
        self.len_a = len(dataset_a)
    
    def __len__(self) -> int:
        return len(self.dataset_a) + len(self.dataset_b)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        """Return image and domain label."""
        if idx < self.len_a:
            return self.dataset_a[idx], 'A'
        else:
            return self.dataset_b[idx - self.len_a], 'B'


def create_cut_dataloaders(config: dict, 
                          domain_a_dir: str,
                          domain_b_dir: str) -> Tuple[DataLoader, DataLoader]:
    """
    Create paired dataloaders for CUT training.
    
    Args:
        config: Configuration dict
        domain_a_dir: Path to synthetic composites
        domain_b_dir: Path to MACS frames (deduplicated)
    
    Returns:
        (train_loader, val_loader) where val_loader is same as train but shuffled differently
    """
    # Create datasets
    dataset_a = DomainADataset(
        domain_a_dir,
        config,
        num_augmentations=config['augmentation']['domain_a']['augmentation_multiplier']
    )
    
    dataset_b = DomainBDataset(domain_b_dir, config)
    
    # Create joint dataset
    joint_dataset = CUTJointDataset(dataset_a, dataset_b)
    
    # Create sampler (balances A and B)
    sampler = CUTBalancedSampler(
        dataset_a,
        dataset_b,
        batch_size=config['training']['batch_size'],
        shuffle_b=True
    )
    
    # Create dataloader
    train_loader = DataLoader(
        joint_dataset,
        batch_size=config['training']['batch_size'],
        sampler=sampler,
        num_workers=config['dataloader']['num_workers'],
        pin_memory=config['dataloader']['pin_memory'],
        prefetch_factor=config['dataloader']['prefetch_factor'],
        persistent_workers=config['dataloader']['num_workers'] > 0
    )
    
    print(f"[DataLoader] Created train loader with ~{len(train_loader)} batches per epoch")
    print(f"  Domain A: {len(dataset_a)} samples (effective with augmentation)")
    print(f"  Domain B: {len(dataset_b)} real OR frames")
    
    return train_loader, (dataset_a, dataset_b)
