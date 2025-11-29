from torch import nn
from .schemas import LayerType


_ACTIVATION_REGISTRY = {
    LayerType.LINEAR: nn.Identity,
    LayerType.RELU: nn.ReLU,
    LayerType.TANH: nn.Tanh,
    LayerType.GELU: nn.GELU,
}


def get_activation(layer_type: LayerType) -> nn.Module:
    activation_cls = _ACTIVATION_REGISTRY.get(layer_type)
    if activation_cls is None:
        raise ValueError(f"Unsupported activation for LayerType={layer_type}")
    return activation_cls()


def build_mlp(
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: LayerType = LayerType.RELU,
    dropout: float = 0.0,
    use_batch_norm: bool = False,
) -> nn.Sequential:
    dims = [input_dim] + hidden_dims + [output_dim]
    layers: list[nn.Module] = []
    for idx in range(len(dims) - 1):
        in_dim, out_dim = dims[idx], dims[idx + 1]
        layers.append(nn.Linear(in_dim, out_dim))
        is_last_layer = idx == len(dims) - 2
        if not is_last_layer:
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(get_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def build_conv_stack(
    in_channels: int,
    channels: list[int],
    activation: LayerType = LayerType.RELU,
    use_batch_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr_channels = in_channels
    for out_channels in channels:
        layers.append(nn.Conv2d(curr_channels, out_channels, kernel_size=3, padding=1))
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(get_activation(activation))
        layers.append(nn.MaxPool2d(kernel_size=2))
        curr_channels = out_channels
    return nn.Sequential(*layers)


def build_conv_transpose_stack(
    in_channels: int,
    channels: list[int],
    activation: LayerType = LayerType.RELU,
    use_batch_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr_channels = in_channels
    for out_channels in channels:
        layers.append(
            nn.ConvTranspose2d(
                curr_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            )
        )
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(get_activation(activation))
        curr_channels = out_channels
    return nn.Sequential(*layers)
    