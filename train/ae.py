from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from data.load_data import PendulumDataset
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
    dataset = PendulumDataset(**config.data)
    dataloader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        drop_last=False,
    )
    model = AutoEncoder(config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    for epoch in range(config.training.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in dataloader:
            states = batch['state'].to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(states)
            loss = reconstruction_loss(output['reconstruction'], states)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * states.size(0)

        epoch_loss /= len(dataset)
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
