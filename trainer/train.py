import sys
import yaml
import json
import torch
from pathlib import Path
from torch.utils.data import DataLoader, random_split
import torch.optim as optim

# Add root to pythonpath
root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from dataset import DrishtiDataset
from losses import TotalLoss
from trainer import Trainer

# The model path based on the file structure
from enhancement_net.models.enhancement.enhancement_net import DrishtiEnhance, count_parameters

def load_config(config_path="configs/train.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    print("="*50)
    print(" DrishtiEnhance V1 - Training Pipeline Initialization")
    print("="*50)
    
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device selected: {device}")
    
    # 1. Dataset
    print(f"[*] Loading Dataset...")
    full_dataset = DrishtiDataset(config['paths']['inputs_dir'], config['paths']['targets_dir'])
    total_samples = len(full_dataset)
    print(f"    Total matched pairs found: {total_samples}")
    
    # Split 90/11 (or 90% / 10%)
    val_size = max(1, int(0.1 * total_samples))
    train_size = total_samples - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    print(f"    Training samples: {train_size}")
    print(f"    Validation samples: {val_size}")
    
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 2. Model
    model = DrishtiEnhance()
    params = count_parameters(model)
    print(f"[*] Model initialized: DrishtiEnhance ({params:,} trainable parameters)")
    
    # 3. Loss, Optimizer, Scheduler
    criterion = TotalLoss(l1_weight=config['loss']['l1_weight'], edge_weight=config['loss']['edge_weight'])
    optimizer = optim.Adam(model.parameters(), 
                           lr=float(config['training']['lr']), 
                           weight_decay=float(config['training']['weight_decay']))
                           
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    # 4. Trainer
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, scheduler, device, config)
    
    # Auto-resume from best checkpoint if it exists
    best_ckpt_path = Path(config['paths']['checkpoints_dir']) / "best.pt"
    if best_ckpt_path.exists():
        print(f"[*] Found checkpoint {best_ckpt_path}. Loading...")
        trainer.load_checkpoint(best_ckpt_path)
    
    print("\n[*] Starting Training Phase...")
    best_val_loss, total_time = trainer.fit()
    print("[*] Training Complete!")
    
    # 5. Output Summary
    summary = {
        "status": "Success",
        "best_val_loss": best_val_loss,
        "total_time_seconds": total_time,
        "epochs_completed": config['training']['epochs'],
        "model_parameters": params
    }
    
    summary_path = Path("outputs") / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[*] Summary saved to {summary_path}")

if __name__ == "__main__":
    main()
