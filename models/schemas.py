from enum import Enum
from typing import Any
from dataclasses import dataclass, field


class LayerType(Enum):
    LINEAR = "linear"
    TANH = "tanh"
    RELU = "relu"
    GELU = "gelu"


class ComponentType(Enum):
    ENCODER = "MLPencoder"
    DECODER = "MLPdecoder"
    CNN_ENCODER = "CNNencoder"
    CNN_DECODER = "CNNdecoder"


@dataclass
class Layer_dict:
    input_dim: int
    output_dim: int
    depth_idx: int
    ModelType: LayerType


@dataclass
class ComponentDict:
    component_type: ComponentType
    depth: int
    depth_downsample: list[int]
    layer_list: list[Any]
    input_dim: int
    output_dim: int

    def __post_init__(self):
        assert self.depth == len(self.depth_downsample), (
            f"depth ({self.depth}) must equal len(depth_downsample) "
            f"({len(self.depth_downsample)})"
        )


@dataclass
class InputParams:
    """Flexible configuration for autoencoders (MLP or CNN)."""

    input_dim: int
    latent_dim: int
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    activation: LayerType = LayerType.RELU
    dropout: float = 0.0
    use_batch_norm: bool = False
    cnn_channels: list[int] | None = None


@dataclass
class SINDyParams:
    latent_dim: int
    poly_order: int = 3
    include_sine: bool = False
    include_constant: bool = True
    threshold: float = 1e-3
    l1_weight: float = 1e-5
    library_scaling: float = 1.0


@dataclass
class FSQParams:
    levels: int = 8
    beta: float = 0.25


@dataclass
class TrainingParams:
    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 1e-3
    log_every: int = 50
