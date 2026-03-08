"""Loss tracking utility for training visualization."""
from typing import Dict, List
import matplotlib.pyplot as plt


class LossTracker:
    """Track and visualize training losses across epochs."""
    
    def __init__(self):
        self.train_losses: Dict[str, List[float]] = {}
        self.val_losses: Dict[str, List[float]] = {}
        self.train_refinement_losses: Dict[str, List[float]] = {}
        self.val_refinement_losses: Dict[str, List[float]] = {}
        self.sindy_model_terms: List[int] = []
    
    def update_losses(self, losses: Dict[str, float], split: str = 'train'):
        """Update loss history for training phase."""
        target = self.train_losses if split == 'train' else self.val_losses
        for key, val in losses.items():
            if key not in target:
                target[key] = []
            target[key].append(val)
    
    def update_refinement_losses(self, losses: Dict[str, float], split: str = 'train'):
        """Update loss history for refinement phase."""
        target = self.train_refinement_losses if split == 'train' else self.val_refinement_losses
        for key, val in losses.items():
            if key not in target:
                target[key] = []
            target[key].append(val)
    
    def print_losses(self, epoch: int, phase: str = 'training'):
        """Print current losses."""
        if phase == 'training':
            train_losses = self.train_losses
            val_losses = self.val_losses
        else:
            train_losses = self.train_refinement_losses
            val_losses = self.val_refinement_losses
        
        train_total = train_losses.get('total', [0])[-1] if train_losses.get('total') else 0
        val_total = val_losses.get('total', [0])[-1] if val_losses.get('total') else 0
        
        print(f"Epoch {epoch} | Train: {train_total:.6f} | Val: {val_total:.6f}")
    
    def plot_all_losses(self, save_name: str = 'model', print_frequency: int = 1):
        """Plot training and refinement losses."""
        # Plot training losses
        if self.train_losses:
            fig, ax = plt.subplots(figsize=(10, 6))
            epochs = range(0, len(list(self.train_losses.values())[0]) * print_frequency, print_frequency)
            for key, values in self.train_losses.items():
                ax.plot(epochs[:len(values)], values, label=f'train_{key}')
            for key, values in self.val_losses.items():
                ax.plot(epochs[:len(values)], values, '--', label=f'val_{key}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('Training Phase Losses')
            ax.legend()
            ax.set_yscale('log')
            plt.tight_layout()
            plt.savefig(f'{save_name}_training_errors.png', dpi=150)
            plt.close()
        
        # Plot refinement losses
        if self.train_refinement_losses:
            fig, ax = plt.subplots(figsize=(10, 6))
            epochs = range(0, len(list(self.train_refinement_losses.values())[0]) * print_frequency, print_frequency)
            for key, values in self.train_refinement_losses.items():
                ax.plot(epochs[:len(values)], values, label=f'train_{key}')
            for key, values in self.val_refinement_losses.items():
                ax.plot(epochs[:len(values)], values, '--', label=f'val_{key}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('Refinement Phase Losses')
            ax.legend()
            ax.set_yscale('log')
            plt.tight_layout()
            plt.savefig(f'{save_name}_refinement_errors.png', dpi=150)
            plt.close()
