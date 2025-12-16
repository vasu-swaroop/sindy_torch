import torch
import torch.optim as optim
from typing import Tuple
from torch.utils.data import Dataset

from data.load_data import build_dataset
from models.autoencoders import SINDyAutoEncoder
from models.schemas import SINDyAEConfig

def create_model_and_dataset(config: SINDyAEConfig) -> Tuple[SINDyAutoEncoder, Dataset]:
    """Create the SINDy Autoencoder model and the dataset."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset
    dataset = build_dataset(config.data)
    
    # Model
    model = SINDyAutoEncoder(config.model, config.sindy).to(device)
    
    return model, dataset

def create_optimizer(model: torch.nn.Module, config: SINDyAEConfig) -> optim.Optimizer:
    """Create the optimizer for the model."""
    return optim.AdamW(model.parameters(), lr=config.training.learning_rate)
