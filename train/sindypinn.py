from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.load_data import PendulumDataset
from losses.recon_losses import pinn_residual_loss
from models.schemas import TrainingParams


class PendulumPINN(nn.Module):
	def __init__(self, hidden_dims: list[int]) -> None:
		super().__init__()
		layers = []
		dims = [1] + hidden_dims + [1]
		for idx in range(len(dims) - 1):
			layers.append(nn.Linear(dims[idx], dims[idx + 1]))
			if idx < len(dims) - 2:
				layers.append(nn.SiLU())
		self.network = nn.Sequential(*layers)

	def forward(self, t: torch.Tensor) -> torch.Tensor:
		return self.network(t)


@dataclass
class PINNConfig:
	data: dict
	training: TrainingParams
	hidden_dims: list[int]
	data_weight: float = 1.0
	physics_weight: float = 1.0


def train_pinn(config: PINNConfig) -> PendulumPINN:
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	dataset = PendulumDataset(**config.data)
	loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True)
	model = PendulumPINN(config.hidden_dims).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

	for epoch in range(config.training.epochs):
		running_data = 0.0
		running_phys = 0.0
		for batch in loader:
			optimizer.zero_grad(set_to_none=True)
			time = batch['time'].to(device).view(-1, 1).requires_grad_(True)
			states = batch['state'].to(device)

			preds = model(time)
			data_loss = F.mse_loss(preds, states)

			ones = torch.ones_like(preds)
			dtheta_dt = torch.autograd.grad(
				preds,
				time,
				grad_outputs=ones,
				create_graph=True,
				retain_graph=True,
			)[0]
			d2theta_dt2 = torch.autograd.grad(
				dtheta_dt,
				time,
				grad_outputs=torch.ones_like(dtheta_dt),
				create_graph=True,
			)[0]
			physics_residual = d2theta_dt2 + torch.sin(preds)
			physics_loss = pinn_residual_loss(physics_residual)

			loss = config.data_weight * data_loss + config.physics_weight * physics_loss
			loss.backward()
			optimizer.step()

			running_data += data_loss.item() * states.size(0)
			running_phys += physics_loss.item() * states.size(0)

		running_data /= len(dataset)
		running_phys /= len(dataset)
		if (epoch + 1) % config.training.log_every == 0:
			print(
				f"Epoch {epoch+1}: data_loss={running_data:.6f}, physics_loss={running_phys:.6f}"
			)

	return model


def main() -> None:
	config = PINNConfig(
		data=dict(n_ics=64, t0=0.0, t1=10.0, dt=0.05, state_dim=1),
		training=TrainingParams(epochs=500, batch_size=512, learning_rate=1e-3, log_every=50),
		hidden_dims=[64, 64, 64],
		data_weight=1.0,
		physics_weight=5.0,
	)
	train_pinn(config)


if __name__ == "__main__":
	main()
