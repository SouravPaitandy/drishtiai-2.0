import os
import time
import json
from pathlib import Path
import torch
import torch.nn as nn
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        
        self.epochs = config['training']['epochs']
        self.max_norm = config['training']['max_norm']
        self.early_stop_patience = config['training'].get('early_stop_patience', 10)
        self.checkpoints_dir = Path(config['paths']['checkpoints_dir'])
        self.preview_dir = Path(config['paths']['preview_dir'])
        self.curves_dir = Path(config['paths']['curves_dir'])
        self.logs_dir = Path(config['paths']['logs_dir'])
        
        # History
        self.start_epoch = 1
        self.train_losses = []
        self.val_losses = []
        self.lrs = []
        
        # Early Stopping State
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        
        # Setup logging
        self.log_file = self.logs_dir / "training.log"
        if not self.log_file.exists():
            with open(self.log_file, 'w') as f:
                f.write("Epoch,Train_Loss,Val_Loss,LR,Time,ETA\n")

    def _log(self, msg):
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(f"{msg}\n")
            
    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.lrs = checkpoint.get('lrs', [])
        if len(self.lrs) < len(self.train_losses):
            # Pad missing LR history with the initial LR (1e-4) or current LR
            pad_length = len(self.train_losses) - len(self.lrs)
            current_lr = self.optimizer.param_groups[0]['lr']
            self.lrs = [current_lr] * pad_length + self.lrs
            
        self.best_val_loss = min(self.val_losses) if self.val_losses else float('inf')
        self._log(f"[*] Resumed from checkpoint: {path} at epoch {checkpoint['epoch']}")

    def _save_checkpoint(self, epoch, is_best=False):
        if not is_best:
            return  # Save the best model only as requested

        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'lrs': self.lrs,
        }
        
        best_path = self.checkpoints_dir / "best.pt"
        torch.save(state, best_path)

    def _generate_previews(self, epoch):
        self.model.eval()
        count = 0
        
        with torch.no_grad():
            for inputs, targets, fnames in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                outputs = self.model(inputs)
                
                for i in range(inputs.size(0)):
                    if count >= 4:
                        return
                        
                    inp = inputs[i].cpu().numpy().transpose(1, 2, 0)
                    tgt = targets[i].cpu().numpy().transpose(1, 2, 0)
                    out = outputs[i].cpu().numpy().transpose(1, 2, 0)
                    
                    # Difference Heatmap (absolute difference between pred and target, summed across channels)
                    diff = np.abs(out - tgt)
                    heatmap = np.sum(diff, axis=-1)
                    
                    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
                    axes[0].imshow(inp)
                    axes[0].set_title("Original (Foggy)")
                    axes[0].axis('off')
                    
                    axes[1].imshow(tgt)
                    axes[1].set_title("Target (DehazeFormer)")
                    axes[1].axis('off')
                    
                    axes[2].imshow(out)
                    axes[2].set_title("Prediction (DrishtiEnhance)")
                    axes[2].axis('off')
                    
                    im = axes[3].imshow(heatmap, cmap='hot')
                    axes[3].set_title("Difference Heatmap")
                    axes[3].axis('off')
                    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
                    
                    out_path = self.preview_dir / f"preview_epoch_{epoch}_img_{count}.png"
                    plt.tight_layout()
                    plt.savefig(out_path, dpi=150)
                    plt.close(fig)
                    
                    count += 1
                if count >= 4:
                    break

    def _generate_curves(self):
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.train_losses, label='Train Loss')
        plt.plot(epochs, self.val_losses, label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.curves_dir / 'loss_curve.png', dpi=300)
        plt.close()
        
        # LR Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, self.lrs, label='Learning Rate', color='orange')
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epochs')
        plt.ylabel('LR')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.curves_dir / 'lr_curve.png', dpi=300)
        plt.close()

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        
        for inputs, targets, _ in self.train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            
            loss = self.criterion(outputs, targets)
            loss.backward()
            
            # Gradient Clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            
            self.optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            
        return total_loss / len(self.train_loader.dataset)

    def validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets, _ in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item() * inputs.size(0)
                
        return total_loss / len(self.val_loader.dataset)

    def fit(self):
        start_time = time.time()
        
        for epoch in range(self.start_epoch, self.epochs + 1):
            epoch_start_time = time.time()
            
            train_loss = self.train_epoch()
            val_loss = self.validate_epoch()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.lrs.append(current_lr)
            
            self.scheduler.step(val_loss)
            
            # Checkpointing and Early Stopping
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1
                
            self._save_checkpoint(epoch, is_best)
            
            # Previews & Curves
            self._generate_previews(epoch)
            self._generate_curves()
            
            epoch_time = time.time() - epoch_start_time
            total_elapsed = time.time() - start_time
            avg_time_per_epoch = total_elapsed / epoch
            eta = avg_time_per_epoch * (self.epochs - epoch)
            
            # Format output
            eta_str = time.strftime('%H:%M:%S', time.gmtime(eta))
            time_str = time.strftime('%H:%M:%S', time.gmtime(epoch_time))
            
            log_str = f"Epoch: {epoch:03d}/{self.epochs:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.2e} | Time: {time_str} | ETA: {eta_str}"
            self._log(log_str)
            
            if self.epochs_no_improve >= self.early_stop_patience:
                self._log(f"[*] Early stopping triggered after {epoch} epochs (no improvement for {self.early_stop_patience} epochs).")
                break
            
        return self.best_val_loss, time.time() - start_time
