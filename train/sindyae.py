from __future__ import annotations
from tqdm import tqdm
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from data.load_data import PendulumDataset
from losses.recon_losses import reconstruction_loss, sindy_loss
from models.autoencoders import SINDyAutoEncoder
from models.schemas import InputParams, SINDyParams, TrainingParams, LayerType
from models.sindy import print_sindy_equations

@dataclass
class SINDyAEConfig:
	data: dict
	model: InputParams
	sindy: SINDyParams
	training: TrainingParams
	recon_weight: float = 1.0
	sindy_weight: float = 1.0



def train_sindy_autoencoder(config: SINDyAEConfig) -> SINDyAutoEncoder:
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	dataset = PendulumDataset(**config.data)
	loader = DataLoader(
		dataset,
		batch_size=config.training.batch_size,
		shuffle=True,
	)
	model = SINDyAutoEncoder(config.model, config.sindy).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

	for epoch in tqdm(range(config.training.epochs)):
		epoch_recon = 0.0
		epoch_sindy = 0.0
		for batch in loader:
			states = batch['state'].to(device)
			derivatives = batch['derivative'].to(device)
			optimizer.zero_grad(set_to_none=True)
			outputs = model(states)
			recon = reconstruction_loss(outputs['reconstruction'], states)
			dyn_loss, _ = sindy_loss(
				outputs['sindy_dynamics'], derivatives, outputs['coefficients'], config.sindy.l1_weight
			)
			loss = config.recon_weight * recon + config.sindy_weight * dyn_loss
			loss.backward()
			optimizer.step()
			epoch_recon += recon.item() * states.size(0)
			epoch_sindy += dyn_loss.item() * states.size(0)

		epoch_recon /= len(dataset)
		epoch_sindy /= len(dataset)
		if (epoch + 1) % config.training.log_every == 0:
			print(
				f"Epoch {epoch+1}: recon={epoch_recon:.5f}, sindy={epoch_sindy:.5f}"
			)
			print_sindy_equations(model.sindy)

	model.sindy.sparsify()
	return model


def main() -> None:
	config = SINDyAEConfig(
		data=dict(n_ics=128, t0=0.0, t1=10.0, dt=0.05, state_dim=1),
		model=InputParams(
			input_dim=1,
			latent_dim=3,
			hidden_dims=[128, 64, 32],
			activation=LayerType.TANH,
			dropout=0.0,
			use_batch_norm=False,
		),
		sindy=SINDyParams(latent_dim=3, poly_order=3, include_sine=True, threshold=1e-3, l1_weight=1e-5),
		training=TrainingParams(epochs=30000, batch_size=2048, learning_rate=1e-3, log_every=50),
		recon_weight=1.0,
		sindy_weight=10.0,
	)
	train_sindy_autoencoder(config)


if __name__ == "__main__":
	main()
