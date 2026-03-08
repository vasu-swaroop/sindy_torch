"""Centralized configuration schemas for SINDy models and training."""
from enum import Enum
from typing import Any, Callable, Optional, Sequence, Union
from dataclasses import dataclass, field
from torch import nn
import dataclasses


# === Enums ===

class LayerType(Enum):
    """Activation types for build_mlp style."""
    LINEAR = "linear"
    TANH = "tanh"
    RELU = "relu"
    GELU = "gelu"


class Initialization(Enum):
    """Weight initialization methods."""
    XAVIER = 'xavier'
    KAIMING = 'kaiming'

    def __call__(self, tensor):
        if self == Initialization.XAVIER:
            return nn.init.xavier_normal_(tensor)
        elif self == Initialization.KAIMING:
            return nn.init.kaiming_normal_(tensor)


class Activation(Enum):
    """Activation function enum with callable interface."""
    RELU = nn.ReLU
    ELU = nn.ELU
    TANH = nn.Tanh
    IDENTITY = nn.Identity
    
    def __call__(self):
        return self.value()


class ComponentType(Enum):
    ENCODER = "MLPencoder"
    DECODER = "MLPdecoder"
    CNN_ENCODER = "CNNencoder"
    CNN_DECODER = "CNNdecoder"


# === Model Configuration ===

@dataclass
class MLPConfig:
    """Configuration for MLP layers."""
    weights: list[int]  # hidden layer widths
    activation: Activation
    out_dim: int
    input_dim: int
    initialization: Initialization = Initialization.XAVIER


@dataclass
class SINDyConfig:
    """SINDy library configuration with function options."""
    latent_dim: int
    model_order: int = 1
    poly_order: int = 2
    include_sine: bool = False
    include_tan: bool = False
    include_log: bool = False
    include_exp: bool = False
    include_reciprocal_func: bool = False
    include_constant: bool = True
    threshold: float = 1e-3
    l1_weight: float = 1e-5
    library_scaling: float = 1.0
    # Coefficient initialization
    innitialization_type: str | None = None
    innitialization_set: tuple | None = (1,)
    
    def __post_init__(self):
        if self.model_order != 1:
            raise ValueError("Only first order ODE supported as of now")


@dataclass
class SINDyAEConfig:
    """Full SINDy Autoencoder configuration."""
    encoder_config: MLPConfig
    decoder_config: MLPConfig
    class_config: MLPConfig
    sindy_config: SINDyConfig


# === Loss Configuration ===

@dataclass
class LossWeights:
    """Loss weight configuration for SINDy training."""
    recon_wt: float
    sindy_wt_x: float
    sindy_wt_z: float
    class_wt: float
    l1_reg: float
    sindy_reg_wt: float


# === Training Configuration ===

@dataclass
class TrainSettings:
    """Training hyperparameters."""
    optimizer: str
    lr: float
    num_epochs: int
    batch_size: int
    refinement_epochs: int = 0
    threshold_frequency: int = 50
    coefficient_threshold: float = 0.1
    sequential_thresholding: bool = True
    max_active_terms: int = None
    # Validation
    val_split: float = 0.0
    val_batch_size: Optional[int] = None
    log_every: int = 50


# === Data Configuration ===

@dataclass
class ODEDataConfig:
    """Configuration for generating trajectories from an arbitrary ODE."""
    ode_func: Optional[Callable] = None
    ode_func_path: Optional[str] = None
    n_ics: int = 10
    t0: float = 0.0
    t1: float = 10.0
    dt: float = 0.02
    state_dim: int = 1
    raise_to_dim: Optional[int] = None
    raise_type: str = "pad_zero"
    stable_alpha: float = 1.0
    ic_range: Optional[Sequence[tuple[float, float]]] = None


# === Auxiliary Configs (for build_mlp style) ===

@dataclass
class InputParams:
    """Configuration for autoencoders using build_mlp."""
    input_dim: int
    latent_dim: int
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    activation: LayerType = LayerType.RELU
    dropout: float = 0.0
    use_batch_norm: bool = False
    cnn_channels: list[int] | None = None
    
    def __post_init__(self):
        if isinstance(self.activation, str):
            self.activation = LayerType(self.activation)


@dataclass 
class SINDyParams:
    """Simplified SINDy params for SINDyAutoEncoder."""
    latent_dim: int
    poly_order: int = 3
    include_sine: bool = False
    include_constant: bool = True
    threshold: float = 1e-3
    l1_weight: float = 1e-5
    library_scaling: float = 1.0


@dataclass
class FSQParams:
    """Finite Scalar Quantization params."""
    levels: int = 8
    beta: float = 0.25


@dataclass
class TrainingParams:
    """Training params for run_train.py style."""
    epochs: int = 1000
    batch_size: int = 512
    learning_rate: float = 1e-3
    log_every: int = 50
    val_split: float = 0.0
    val_batch_size: Optional[int] = None
    sequential_thresholding: bool = True
    threshold_frequency: int = 50
    coefficient_threshold: float = 1e-3
    refinement_epochs: int = 0


@dataclass
class SINDyAEConfigAlt:
    """Alternative config for run_train.py style training."""
    data: Union[dict, ODEDataConfig]
    model: InputParams
    sindy: SINDyParams
    training: TrainingParams
    recon_weight: float = 1.0
    sindy_weight: float = 1.0
    seed: int = 0

    @classmethod
    def from_dict(cls, cfg: dict) -> "SINDyAEConfigAlt":
        """Recursively instantiate config from dictionary."""
        data_cfg = cfg.get("data", {})
        if isinstance(data_cfg, dict) and "ode_func" in data_cfg:
            data_cfg = ODEDataConfig(**data_cfg)
        
        return cls(
            data=data_cfg,
            model=InputParams(**cfg.get("model", {})),
            sindy=SINDyParams(**cfg.get("sindy", {})),
            training=TrainingParams(**cfg.get("training", {})),
            recon_weight=cfg.get("recon_weight", 1.0),
            sindy_weight=cfg.get("sindy_weight", 1.0),
            seed=cfg.get("seed", 0),
        )


# === Legacy Dataclasses ===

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
        assert self.depth == len(self.depth_downsample)
