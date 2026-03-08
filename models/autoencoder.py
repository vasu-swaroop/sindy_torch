"""SINDy Autoencoder with classification head and Jacobian-based dynamics."""
from torch.autograd.functional import jacobian
import torch
from torch import nn
import math
from einops import einsum
from torch.func import jacrev, vmap

# Import schemas from centralized location
from .schemas import (
    Activation, Initialization, MLPConfig, 
    SINDyConfig, SINDyAEConfig
)


class MLP(nn.Module):
    """Multi-layer perceptron with configurable architecture."""
    
    def __init__(self, ae_config: MLPConfig):
        super().__init__()
        self.layers = []
        weights = [ae_config.input_dim] + ae_config.weights
        self.init_fn = ae_config.initialization
        
        # Hidden layers
        for i in range(len(weights) - 1):
            self.layers.append(nn.Linear(weights[i], weights[i+1]))
            self.layers.append(ae_config.activation())
        
        # Output layer (no activation)
        self.layers.append(nn.Linear(weights[-1], ae_config.out_dim))
        self.layers = nn.ModuleList(self.layers)
        self.apply(self._init_weights)

    def _init_weights(self, x):
        if isinstance(x, nn.Linear):
            self.init_fn(x.weight)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class SINDy(nn.Module):
    """SINDy library and coefficient module."""
    
    def __init__(self, sindy_config: SINDyConfig):
        super().__init__()
        self.sindy_config = sindy_config
        self.library_size = self._count_library_size()

        # Learnable coefficients
        self.coefficients = nn.Parameter(
            torch.ones(self.library_size, sindy_config.latent_dim)
        )
        # Mask for thresholding (buffer = not a parameter)
        self.register_buffer(
            "coefficient_mask", 
            torch.ones(self.library_size, sindy_config.latent_dim)
        )
        self._init_coefficients()

    @torch.no_grad()
    def _init_coefficients(self):
        """Initialize SINDy coefficients based on config."""
        init_type = self.sindy_config.innitialization_type
        value_set = self.sindy_config.innitialization_set
        
        if init_type == 'uniform_discrete':
            values = torch.tensor(value_set, device=self.coefficients.device,
                                  dtype=self.coefficients.dtype)
            idx = torch.randint(0, len(values), self.coefficients.shape,
                               device=self.coefficients.device)
            self.coefficients.copy_(values[idx])
        elif init_type == 'uniform_continuous':
            assert len(value_set) == 2, "Value set must be (min, max)"
            nn.init.uniform_(self.coefficients, value_set[0], value_set[1])
        elif init_type == 'xavier':
            nn.init.xavier_normal_(self.coefficients)
        elif init_type == 'kaiming':
            nn.init.kaiming_normal_(self.coefficients)

    def _count_library_size(self) -> int:
        """Count total number of library terms."""
        config = self.sindy_config
        count = 1  # constant term
        count += config.latent_dim  # linear terms
        
        # Nonlinear function transformations
        for flag in [config.include_sine, config.include_tan, config.include_log,
                     config.include_exp, config.include_reciprocal_func]:
            if flag:
                count += config.latent_dim
        
        # Polynomial terms
        for order in range(2, config.poly_order + 1):
            count += math.comb(config.latent_dim + order - 1, order)
        
        return count

    def _build_library(self, z: torch.Tensor) -> torch.Tensor:
        """Construct the SINDy feature library matrix."""
        config = self.sindy_config
        batch_size, latent_dim = z.shape
        device, dtype = z.device, z.dtype
        
        features = [torch.ones(batch_size, device=device, dtype=dtype)]  # constant
        
        # Linear terms
        for i in range(latent_dim):
            features.append(z[:, i])
        
        # Nonlinear transforms
        if config.include_reciprocal_func:
            for i in range(latent_dim):
                features.append(1.0 / (1.0 + z[:, i] ** 2))
        if config.include_tan:
            for i in range(latent_dim):
                features.append(torch.tan(z[:, i]))
        if config.include_log:
            for i in range(latent_dim):
                features.append(torch.log(z[:, i]))
        if config.include_exp:
            for i in range(latent_dim):
                features.append(torch.exp(z[:, i]))
        if config.include_sine:
            for i in range(latent_dim):
                features.append(torch.sin(z[:, i]))
        
        # Polynomial terms
        for order in range(2, config.poly_order + 1):
            for indices in self._poly_indices(order, latent_dim):
                term = z[:, indices[0]]
                for idx in indices[1:]:
                    term = term * z[:, idx]
                features.append(term)
        
        return torch.stack(features, dim=1)

    def _poly_indices(self, order: int, dim: int):
        """Generate polynomial index combinations."""
        if order == 2:
            for i in range(dim):
                for j in range(i, dim):
                    yield (i, j)
        elif order == 3:
            for i in range(dim):
                for j in range(i, dim):
                    for k in range(j, dim):
                        yield (i, j, k)
        elif order == 4:
            for i in range(dim):
                for j in range(i, dim):
                    for k in range(j, dim):
                        for p in range(k, dim):
                            yield (i, j, k, p)
        elif order == 5:
            for i in range(dim):
                for j in range(i, dim):
                    for k in range(j, dim):
                        for p in range(k, dim):
                            for q in range(p, dim):
                                yield (i, j, k, p, q)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return the library matrix."""
        return self._build_library(z)


class SINDyAE(nn.Module):
    """SINDy Autoencoder with classification head."""
    
    def __init__(self, sindy_ae_config: SINDyAEConfig):
        super().__init__()
        self.encoder = MLP(sindy_ae_config.encoder_config)
        self.decoder = MLP(sindy_ae_config.decoder_config)
        self.classification_head = MLP(sindy_ae_config.class_config)
        self.sindy = SINDy(sindy_ae_config.sindy_config)

    def forward(self, x: torch.Tensor) -> dict:
        # Encode
        z = self.encoder(x)
        
        # Compute Jacobians for dynamics
        enc_grads = vmap(jacrev(self.encoder))(x)
        
        # Decode (reconstruction)
        x_recon = self.decoder(z)
        dec_grads = vmap(jacrev(self.decoder))(z)
        
        # Classification
        class_score = self.classification_head(z)
        
        # SINDy prediction
        feature_matrix = self.sindy(z)
        masked_coeffs = self.sindy.coefficients * self.sindy.coefficient_mask
        sindy_predict = einsum(feature_matrix, masked_coeffs, 'B F, F d -> B d')
        
        return {
            'z': z,
            'enc_grads': enc_grads,
            'dec_grads': dec_grads,
            'x_recon': x_recon,
            'class_score': class_score,
            'sindy_predict': sindy_predict,
            'feature_matrix': feature_matrix
        }


# === Factory function ===

def create_sindy_ae_config(
    input_dim: int = 1024, 
    latent_dim: int = 8, 
    num_classes: int = 6,
    ae_widths: list[int] = None,
    classifier_widths: list[int] = None,
    poly_order: int = 1,
    include_sine: bool = True,
    include_exp: bool = True
) -> SINDyAEConfig:
    """Create a SINDyAE configuration with sensible defaults."""
    ae_widths = ae_widths or [512, 128, 32]
    classifier_widths = classifier_widths or [8, 8]
    
    encoder_config = MLPConfig(
        weights=ae_widths, 
        activation=Activation.RELU, 
        out_dim=latent_dim, 
        input_dim=input_dim,
        initialization=Initialization.XAVIER
    )
    decoder_config = MLPConfig(
        weights=ae_widths[::-1], 
        activation=Activation.RELU, 
        out_dim=input_dim, 
        input_dim=latent_dim,
        initialization=Initialization.XAVIER
    )
    class_config = MLPConfig(
        weights=classifier_widths, 
        activation=Activation.RELU, 
        out_dim=num_classes, 
        input_dim=latent_dim,
        initialization=Initialization.XAVIER
    )
    sindy_config = SINDyConfig(
        latent_dim=latent_dim, 
        model_order=1, 
        poly_order=poly_order,
        include_sine=include_sine, 
        include_exp=include_exp
    )
    
    return SINDyAEConfig(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        class_config=class_config,
        sindy_config=sindy_config
    )


# Backward compatibility alias
dummy_autoencoder = create_sindy_ae_config


if __name__ == '__main__':
    # Quick test
    config = create_sindy_ae_config()
    model = SINDyAE(config)
    x = torch.randn(10, 1024)
    out = model(x)
    for k, v in out.items():
        print(f"{k}: {v.shape}")
