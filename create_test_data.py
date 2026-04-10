"""
Utility script to create dummy/test datasets for debugging Stage 1 pipeline.

Usage:
    python create_test_data.py --domain-a-size 10 --domain-b-size 100 --image-size 512
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import argparse


def create_synthetic_composite(image_size: int = 512, idx: int = 0) -> Image.Image:
    """
    Create a dummy synthetic composite image (domain A).
    
    Mimics: real surgical background + rendered clip overlay
    """
    # Random background (surgical field)
    bg_color = tuple(np.random.randint(80, 150, 3).tolist())
    img = Image.new('RGB', (image_size, image_size), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Add some texture (simulated surgical field)
    pixels = img.load()
    for i in range(image_size):
        for j in range(image_size):
            noise = np.random.randint(-20, 20)
            r = max(0, min(255, bg_color[0] + noise))
            g = max(0, min(255, bg_color[1] + noise))
            b = max(0, min(255, bg_color[2] + noise))
            pixels[i, j] = (r, g, b)
    
    # Draw a clip-like metallic object (ellipse)
    clip_center_x = image_size // 2 + np.random.randint(-50, 50)
    clip_center_y = image_size // 2 + np.random.randint(-50, 50)
    clip_size = np.random.randint(50, 100)
    
    # Metallic clip (bright, reflective)
    draw.ellipse([
        clip_center_x - clip_size, 
        clip_center_y - clip_size // 2,
        clip_center_x + clip_size, 
        clip_center_y + clip_size // 2
    ], fill=(200, 180, 150), outline=(255, 240, 200))
    
    # Add label
    try:
        draw.text((10, 10), f"X_{idx:03d}", fill=(0, 255, 0))
    except:
        pass  # Font not available
    
    return img


def create_real_or_frame(image_size: int = 512, idx: int = 0) -> Image.Image:
    """
    Create a dummy real OR frame (domain B, MACS-like).
    
    Mimics: real OR footage with tissue, instruments, vignetting
    """
    # OR lighting: typically warmer, more reddish
    bg_color = tuple(np.random.randint(100, 180, 3).tolist())
    img = Image.new('RGB', (image_size, image_size), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Add realistic texture
    pixels = img.load()
    for i in range(image_size):
        for j in range(image_size):
            noise = np.random.randint(-30, 30)
            r = max(0, min(255, bg_color[0] + noise))
            g = max(0, min(255, bg_color[1] + noise - 10))  # Slightly warmer
            b = max(0, min(255, bg_color[2] + noise - 15))
            pixels[i, j] = (r, g, b)
    
    # Add OR-like vignetting (darker at edges)
    for i in range(image_size):
        for j in range(image_size):
            dist_from_center = np.sqrt((i - image_size/2)**2 + (j - image_size/2)**2)
            vignette_factor = 1.0 - (dist_from_center / (image_size * 0.75)) ** 2
            vignette_factor = max(0, min(1, vignette_factor))**0.5
            
            r, g, b = pixels[i, j]
            r = int(r * (0.7 + 0.3 * vignette_factor))
            g = int(g * (0.7 + 0.3 * vignette_factor))
            b = int(b * (0.7 + 0.3 * vignette_factor))
            pixels[i, j] = (r, g, b)
    
    # Add some instrument-like features
    draw.rectangle([50, 50, 150, 200], outline=(100, 100, 100), width=3)
    
    # Add label
    try:
        draw.text((10, 10), f"MACS_{idx:05d}", fill=(0, 255, 0))
    except:
        pass
    
    return img


def create_test_data(domain_a_size: int = 10, 
                    domain_b_size: int = 100,
                    image_size: int = 512):
    """Create test datasets."""
    
    # Create directories
    domain_a_dir = Path('./data/synthetic_composites')
    domain_b_dir = Path('./data/macs_type_y_raw')
    
    domain_a_dir.mkdir(parents=True, exist_ok=True)
    domain_b_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating test data...")
    
    # Domain A: Synthetic composites
    print(f"Creating {domain_a_size} synthetic composites...")
    for i in range(domain_a_size):
        img = create_synthetic_composite(image_size=image_size, idx=i)
        path = domain_a_dir / f"X_{i:03d}.png"
        img.save(path)
        if (i + 1) % 5 == 0:
            print(f"  Created {i+1}/{domain_a_size}")
    
    # Domain B: Real OR frames (MACS-like)
    print(f"Creating {domain_b_size} MACS-like frames...")
    for i in range(domain_b_size):
        img = create_real_or_frame(image_size=image_size, idx=i)
        path = domain_b_dir / f"frame_{i:05d}.png"
        img.save(path)
        if (i + 1) % 20 == 0:
            print(f"  Created {i+1}/{domain_b_size}")
    
    print("\nTest data created successfully!")
    print(f"  Domain A (Synthetic): {domain_a_dir} ({domain_a_size} images)")
    print(f"  Domain B (MACS): {domain_b_dir} ({domain_b_size} images)")
    print(f"\nNext steps:")
    print(f"  1. python train.py config.yaml --preprocess-macs")
    print(f"  2. python train.py config.yaml")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create test datasets')
    parser.add_argument('--domain-a-size', type=int, default=10, help='Number of synthetic images')
    parser.add_argument('--domain-b-size', type=int, default=100, help='Number of MACS frames')
    parser.add_argument('--image-size', type=int, default=512, help='Image size')
    
    args = parser.parse_args()
    
    create_test_data(
        domain_a_size=args.domain_a_size,
        domain_b_size=args.domain_b_size,
        image_size=args.image_size
    )
