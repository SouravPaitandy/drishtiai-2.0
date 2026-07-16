import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class DrishtiDataset(Dataset):
    """
    Supervised student-teacher dataset matching Foggy inputs to DehazeFormer outputs.
    Matches files via exact identical name or with a '_df' suffix.
    """
    def __init__(self, inputs_dir: str, targets_dir: str):
        self.inputs_dir = Path(inputs_dir)
        self.targets_dir = Path(targets_dir)
        
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor()
        ])
        
        # Discover all valid inputs
        valid_exts = {'.png', '.jpg', '.jpeg'}
        self.samples = []
        
        # Cache targets to quickly match
        target_files = [f for f in self.targets_dir.glob('*') if f.suffix.lower() in valid_exts]
        target_stems = {f.stem: f for f in target_files}
        
        for input_path in self.inputs_dir.glob('*'):
            if input_path.suffix.lower() not in valid_exts:
                continue
                
            stem = input_path.stem
            
            # Match target
            target_path = None
            if stem in target_stems:
                target_path = target_stems[stem]
            elif f"{stem}_df" in target_stems:
                target_path = target_stems[f"{stem}_df"]
                
            if target_path:
                self.samples.append((input_path, target_path, input_path.name))
            else:
                # Based on the user's instructions: "Do NOT silently skip files."
                # But also, the data check showed 101 matched, 0 unmatched.
                print(f"[WARNING] Unmatched file: {input_path.name}")
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        in_path, tgt_path, fname = self.samples[idx]
        
        # Load images
        input_img = Image.open(in_path).convert('RGB')
        target_img = Image.open(tgt_path).convert('RGB')
        
        # Convert to tensor [0, 1]
        input_tensor = self.transform(input_img)
        target_tensor = self.transform(target_img)
        
        return input_tensor, target_tensor, fname
