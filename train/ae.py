from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from data.load_data import build_dataset
from data.data_utils import make_train_val_loaders
from train.train_utils import generic_train_epoch
from losses.recon_losses import reconstruction_loss
from models.autoencoders import AutoEncoder
from models.schemas import InputParams, TrainingParams, LayerType


@dataclass
class AEConfig:
    data: dict
    model: InputParams
    training: TrainingParams


def train_autoencoder(config: AEConfig) -> AutoEncoder:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = build_dataset(config.data)
    train_loader, val_loader = make_train_val_loaders(dataset, config.training)
    dataloader = train_loader
    model = AutoEncoder(config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
    def ae_loss_fn(model, batch, device):
        states = batch['state'].to(device)
        output = model(states)
        loss = reconstruction_loss(output['reconstruction'], states)
        return loss, {}

    for epoch in range(config.training.epochs):
        epoch_loss, _ = generic_train_epoch(model, dataloader, optimizer, device, ae_loss_fn)
        if (epoch + 1) % config.training.log_every == 0:
            print(f"Epoch {epoch+1}: recon_loss={epoch_loss:.6f}")

    return model


def main() -> None:
    config = AEConfig(
        data=dict(n_ics=64, t0=0.0, t1=10.0, dt=0.1, state_dim=1),
        model=InputParams(
            input_dim=1,
            latent_dim=2,
            hidden_dims=[64, 64],
            activation=LayerType.RELU,
            dropout=0.0,
            use_batch_norm=False,
        ),
        training=TrainingParams(epochs=200, batch_size=128, learning_rate=1e-3, log_every=25),
    )
    train_autoencoder(config)


if __name__ == "__main__":
    main()
