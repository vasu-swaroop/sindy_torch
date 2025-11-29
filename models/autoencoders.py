from __future__ import annotations

from torch import nn
from .components import build_mlp
from .schemas import InputParams, SINDyParams, FSQParams
from .sindy import SINDyHead
from .fsq import FSQQuantizer


class AutoEncoder(nn.Module):
    """General-purpose MLP autoencoder with configurable depth and activations."""

    def __init__(self, input_params: InputParams) -> None:
        super().__init__()
        self.input_params = input_params
        hidden_dims = input_params.hidden_dims
        self.encoder = build_mlp(
            input_dim=input_params.input_dim,
            hidden_dims=hidden_dims,
            output_dim=input_params.latent_dim,
            activation=input_params.activation,
            dropout=input_params.dropout,
            use_batch_norm=input_params.use_batch_norm,
        )
        self.decoder = build_mlp(
            input_dim=input_params.latent_dim,
            hidden_dims=list(reversed(hidden_dims)),
            output_dim=input_params.input_dim,
            activation=input_params.activation,
            dropout=input_params.dropout,
            use_batch_norm=input_params.use_batch_norm,
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return {
            'latent': latent,
            'reconstruction': reconstruction,
        }


class SINDyAutoEncoder(AutoEncoder):
    """Autoencoder augmented with a differentiable SINDy head."""

    def __init__(self, input_params: InputParams, sindy_params: SINDyParams) -> None:
        super().__init__(input_params)
        self.sindy = SINDyHead(latent_dim=input_params.latent_dim, params=sindy_params)

    def forward(self, x):
        base = super().forward(x)
        latent = base['latent']
        dynamics, library = self.sindy(latent)
        base.update(
            {
                'sindy_dynamics': dynamics,
                'library': library,
                'coefficients': self.sindy.coefficients,
            }
        )
        return base


class FSQAutoEncoder(AutoEncoder):
    """Autoencoder that applies Finite Scalar Quantization (FSQ) in the latent space."""

    def __init__(self, input_params: InputParams, fsq_params: FSQParams) -> None:
        super().__init__(input_params)
        self.quantizer = FSQQuantizer(levels=fsq_params.levels, beta=fsq_params.beta)

    def forward(self, x):
        base = super().forward(x)
        latent = base['latent']
        quantized_latent, commitment_loss = self.quantizer(latent)
        reconstruction = self.decode(quantized_latent)
        base.update(
            {
                'quantized_latent': quantized_latent,
                'commitment_loss': commitment_loss,
                'reconstruction': reconstruction,
            }
        )
        return base


