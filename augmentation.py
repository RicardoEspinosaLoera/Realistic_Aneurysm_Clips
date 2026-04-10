"""
Augmentation strategies for Stage 1 CUT training.

Domain A (synthetic): Aggressive spatial + color augmentation for clip robustness.
Domain B (real OR): Conservative geometric-only augmentation.
"""

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms import functional as TF
from PIL import ImageFilter, ImageEnhance, Image
import random
import cv2
from scipy.ndimage import map_coordinates
from typing import Tuple, Optional


class ElasticDeformation:
    """Elastic deformation (augmentation) for surgical images."""
    
    def __init__(self, alpha: float = 30.0, sigma: float = 3.0, p: float = 0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p
    
    def __call__(self, img: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return img
        
        height, width = img.shape[:2]
        
        # Generate random displacement field
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        dx = np.random.randn(height, width) * self.sigma
        dy = np.random.randn(height, width) * self.sigma
        
        # Smooth displacement field
        from scipy.ndimage import gaussian_filter
        dx = gaussian_filter(dx, self.sigma)
        dy = gaussian_filter(dy, self.sigma)
        
        # Scale and apply
        dx = dx * self.alpha / (self.sigma * np.sqrt(2))
        dy = dy * self.alpha / (self.sigma * np.sqrt(2))
        
        # Apply displacement
        x_new = x + dx
        y_new = y + dy
        
        # Interpolate: handle 3-channel images
        if len(img.shape) == 3:
            warped = np.zeros_like(img)
            for c in range(img.shape[2]):
                warped[:, :, c] = map_coordinates(
                    img[:, :, c], 
                    [y_new, x_new], 
                    order=1, 
                    mode='reflect'
                )
            return warped.astype(img.dtype)
        else:
            return map_coordinates(img, [y_new, x_new], order=1, mode='reflect').astype(img.dtype)


class RandomRotate:
    """Random rotation."""
    
    def __init__(self, max_degrees: float = 15.0):
        self.max_degrees = max_degrees
    
    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.uniform(-self.max_degrees, self.max_degrees)
        return img.rotate(angle, expand=False, fillcolor=(127, 127, 127))


class RandomTranslate:
    """Random translation."""
    
    def __init__(self, max_fraction: float = 0.1):
        self.max_fraction = max_fraction
    
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        tx = random.randint(-int(w * self.max_fraction), int(w * self.max_fraction))
        ty = random.randint(-int(h * self.max_fraction), int(h * self.max_fraction))
        return img.transform(img.size, Image.AFFINE, (1, 0, tx, 0, 1, ty), fillcolor=(127, 127, 127))


class RandomScale:
    """Random scaling."""
    
    def __init__(self, scale_range: Tuple[float, float] = (0.9, 1.1)):
        self.scale_range = scale_range
    
    def __call__(self, img: Image.Image) -> Image.Image:
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        w, h = img.size
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize
        img_scaled = img.resize((new_w, new_h), Image.BILINEAR)
        
        # Pad or crop to original size
        if new_w < w or new_h < h:
            # Pad
            canvas = Image.new('RGB', (w, h), (127, 127, 127))
            offset_x = (w - new_w) // 2
            offset_y = (h - new_h) // 2
            canvas.paste(img_scaled, (offset_x, offset_y))
            return canvas
        else:
            # Crop
            offset_x = (new_w - w) // 2
            offset_y = (new_h - h) // 2
            return img_scaled.crop((offset_x, offset_y, offset_x + w, offset_y + h))


class ColorJitter:
    """Aggressive color augmentation."""
    
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
    
    def __call__(self, img: Image.Image) -> Image.Image:
        # Brightness
        if self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            img = ImageEnhance.Brightness(img).enhance(factor)
        
        # Contrast
        if self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            img = ImageEnhance.Contrast(img).enhance(factor)
        
        # Saturation
        if self.saturation > 0:
            factor = 1.0 + random.uniform(-self.saturation, self.saturation)
            img = ImageEnhance.Color(img).enhance(factor)
        
        # Hue (via HSV)
        if self.hue > 0:
            import colorsys
            pixels = img.load()
            w, h = img.size
            for y in range(h):
                for x in range(w):
                    r, g, b = pixels[x, y][:3] if len(pixels[x, y]) >= 3 else (0, 0, 0)
                    h_val, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                    h_val = (h_val + random.uniform(-self.hue, self.hue)) % 1.0
                    r, g, b = tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h_val, s, v))
                    pixels[x, y] = (r, g, b)
        
        return img


class GaussianBlur:
    """Random Gaussian blur."""
    
    def __init__(self, p: float = 0.3, radius_range: Tuple[float, float] = (0.5, 2.0)):
        self.p = p
        self.radius_range = radius_range
    
    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            radius = random.uniform(self.radius_range[0], self.radius_range[1])
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img


class DomainAugmentation:
    """Aggressive augmentation for Domain A (synthetic composites)."""
    
    def __init__(self, config: dict):
        aug_cfg = config['domain_a']
        
        self.transforms = T.Compose([
            T.RandomHorizontalFlip(p=0.5 if aug_cfg['random_flip'] else 0.0),
            RandomRotate(max_degrees=aug_cfg.get('random_rotate', 15.0)),
            RandomTranslate(max_fraction=aug_cfg.get('random_translate', 0.1)),
            RandomScale(scale_range=aug_cfg.get('random_scale', (0.8, 1.2))),
            ColorJitter(
                brightness=aug_cfg.get('color_jitter', 0.4),
                contrast=aug_cfg.get('color_jitter', 0.4),
                saturation=aug_cfg.get('color_jitter', 0.4),
                hue=aug_cfg.get('color_jitter', 0.4) * 0.25
            ),
            GaussianBlur(p=aug_cfg.get('gaussian_blur', 0.3)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.elastic = ElasticDeformation(
            alpha=aug_cfg.get('elastic_alpha', 30.0),
            sigma=aug_cfg.get('elastic_sigma', 3.0),
            p=1.0 if aug_cfg.get('elastic_deform', False) else 0.0
        )
    
    def __call__(self, img: Image.Image) -> torch.Tensor:
        # Convert to numpy for elastic deformation
        img_np = np.array(img)
        if self.elastic.p > 0:
            img_np = self.elastic(img_np)
            img = Image.fromarray(img_np.astype(np.uint8))
        
        return self.transforms(img)


class DomainBugmentation:
    """Conservative augmentation for Domain B (real OR frames)."""
    
    def __init__(self, config: dict):
        aug_cfg = config['domain_b']
        
        self.transforms = T.Compose([
            T.RandomHorizontalFlip(p=0.5 if aug_cfg['random_flip'] else 0.0),
            RandomRotate(max_degrees=aug_cfg.get('random_rotate', 5.0)),
            RandomTranslate(max_fraction=aug_cfg.get('random_translate', 0.05)),
            RandomScale(scale_range=aug_cfg.get('random_scale', (0.95, 1.05))),
            # NO color jitter for domain B
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.transforms(img)


def get_domain_augmentation(domain: str, config: dict):
    """Factory function to get augmentation pipeline."""
    if domain == 'A':
        return DomainAugmentation(config['augmentation'])
    elif domain == 'B':
        return DomainBugmentation(config['augmentation'])
    else:
        raise ValueError(f"Unknown domain: {domain}")
