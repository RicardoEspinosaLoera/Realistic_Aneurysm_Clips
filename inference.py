"""
Inference utilities for Stage 1 model: translate images using trained checkpoint.
"""

import torch
import yaml
from pathlib import Path
from PIL import Image
from model import CUTModel
import numpy as np
from typing import Union, Optional, Tuple
import torch.nn.functional as F


class Stage1Inference:
    """Inference wrapper for trained CUT model."""
    
    def __init__(self, checkpoint_path: str, config_path: str, device: str = 'cuda'):
        """
        Args:
            checkpoint_path: Path to saved checkpoint
            config_path: Path to config YAML
            device: Device to use
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        self.model = CUTModel(self.config).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.image_size = self.config['dataset']['image_size']
        
        print(f"[Inference] Loaded checkpoint: {checkpoint_path}")
        print(f"[Inference] Device: {self.device}")
    
    def translate_image(self, image_path: Union[str, Path]) -> Image.Image:
        """
        Translate a single image.
        
        Args:
            image_path: Path to input image
        
        Returns:
            Translated PIL Image
        """
        # Load and preprocess
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        
        # Normalize
        img_np = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        # Normalize to [-1, 1]
        img_tensor = 2 * img_tensor - 1
        
        # Inference
        with torch.no_grad():
            translated, _ = self.model(img_tensor)
        
        # Denormalize and convert back
        translated = (translated[0] + 1) / 2  # [-1, 1] -> [0, 1]
        translated = torch.clamp(translated, 0, 1)
        translated = (translated * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        
        return Image.fromarray(translated)
    
    def translate_directory(self, input_dir: str, output_dir: str):
        """
        Translate all images in a directory.
        
        Args:
            input_dir: Directory with input images
            output_dir: Where to save translated images
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find images
        image_paths = list(input_dir.glob('*.png')) + list(input_dir.glob('*.jpg'))
        
        print(f"[Inference] Translating {len(image_paths)} images...")
        
        for img_path in image_paths:
            translated = self.translate_image(img_path)
            output_path = output_dir / f"{img_path.stem}_translated.png"
            translated.save(output_path)
            print(f"  Saved: {output_path}")
