from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from data.load_data import PendulumDataset
from losses.recon_losses import commitment_loss, reconstruction_loss
from models.autoencoders import FSQAutoEncoder
from models.schemas import FSQParams, InputParams, TrainingParams, LayerType


@dataclass
class FSQConfig:
	data: dict
	model: InputParams
	fsq: FSQParams
	training: TrainingParams
	commitment_weight: float = 0.25


def train_fsq_autoencoder(config: FSQConfig) -> FSQAutoEncoder:
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	dataset = PendulumDataset(**config.data)
	loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True)

	model = FSQAutoEncoder(config.model, config.fsq).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

	for epoch in range(config.training.epochs):
		running_loss = 0.0
		for batch in loader:
			states = batch['state'].to(device)
			optimizer.zero_grad(set_to_none=True)
			outputs = model(states)
			recon = reconstruction_loss(outputs['reconstruction'], states)
			commit = commitment_loss(outputs['commitment_loss'], config.commitment_weight)
			loss = recon + commit
			loss.backward()
			optimizer.step()
			running_loss += loss.item() * states.size(0)

		running_loss /= len(dataset)
		if (epoch + 1) % config.training.log_every == 0:
			print(f"Epoch {epoch+1}: total_loss={running_loss:.6f}")

	return model


def main() -> None:
	config = FSQConfig(
		data=dict(n_ics=128, t0=0.0, t1=10.0, dt=0.05, state_dim=1),
		model=InputParams(
			input_dim=1,
			latent_dim=4,
			hidden_dims=[128, 64],
			activation=LayerType.GELU,
			dropout=0.1,
			use_batch_norm=True,
		),
		fsq=FSQParams(levels=16, beta=0.5),
		training=TrainingParams(epochs=200, batch_size=256, learning_rate=5e-4, log_every=25),
		commitment_weight=0.5,
	)
	train_fsq_autoencoder(config)


if __name__ == "__main__":
	main()
