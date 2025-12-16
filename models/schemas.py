from enum import Enum
from typing import Any, Callable, Optional, Sequence, Union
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
    
    def __post_init__(self):
        if isinstance(self.activation, str):
            self.activation = LayerType(self.activation)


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
    epochs: int = 1000
    batch_size: int = 512
    learning_rate: float = 1e-3
    log_every: int = 50
    # fraction of data to hold out for validation (0.0 = no validation)
    val_split: float = 0.0
    # optional separate batch size for validation; if None, use batch_size
    val_batch_size: Optional[int] = None
    
    # SINDy sequential thresholding schedule
    sequential_thresholding: bool = True
    threshold_frequency: int = 50
    coefficient_threshold: float = 1e-3
    
    # Refinement (fine-tuning) phase
    refinement_epochs: int = 0


@dataclass
class ODEDataConfig:
    """Configuration for generating trajectories from an arbitrary ODE.
    
    ode_func: Optional[Callable] -- a callable f(z, t) -> dz/dt. If not provided, an
        import path may be supplied via `ode_func_path`.
    ode_func_path: Optional[str] -- import path string like 'module.submodule:func'
    n_ics, t0, t1, dt -- integration settings
    state_dim -- dimensionality of the base ODE
    raise_to_dim -- if > state_dim, embed the dynamics into a higher dimension
    raise_type -- 'pad_zero' (extra dims have zero dynamics) or 'stable' (extra dims have -alpha*x)
    stable_alpha -- decay rate when raise_type == 'stable'
    ic_range -- sequence of (min,max) tuples or a single (min,max) applied per-dim
    """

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


@dataclass
class SINDyAEConfig:
    data: Union[dict, ODEDataConfig]
    model: InputParams
    sindy: SINDyParams
    training: TrainingParams
    recon_weight: float = 1.0
    sindy_weight: float = 1.0
    # optional seed for reproducible splits
    seed: int = 0

    @classmethod
    def from_dict(cls, cfg: dict) -> "SINDyAEConfig":
        """Recursively instantiate config from dictionary."""
        # Helper to convert dict to dataclass if needed
        def convert(field_cls, field_val):
            if isinstance(field_val, dict) and dataclasses.is_dataclass(field_cls):
                return field_cls(**field_val)
            return field_val

        # Create sub-configs
        # We know specific fields that need conversion
        # Data is special because it can be dict or ODEDataConfig
        data_cfg = cfg.get("data", {})
        if isinstance(data_cfg, dict) and "ode_func" in data_cfg:
             # Try to make it ODEDataConfig if it looks like one
             data_cfg = ODEDataConfig(**data_cfg)
        # Otherwise leave as dict (legacy pendulum) or ODEDataConfig if user passed struct
        
        return cls(
            data=data_cfg,
            model=InputParams(**cfg.get("model", {})),
            sindy=SINDyParams(**cfg.get("sindy", {})),
            training=TrainingParams(**cfg.get("training", {})),
            recon_weight=cfg.get("recon_weight", 1.0),
            sindy_weight=cfg.get("sindy_weight", 1.0),
            seed=cfg.get("seed", 0),
        )

import dataclasses
