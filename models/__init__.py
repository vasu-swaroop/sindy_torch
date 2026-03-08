"""Models package exports."""
from .autoencoders import AutoEncoder, SINDyAutoEncoder, FSQAutoEncoder
from .autoencoder import SINDyAE, SINDy, MLP, create_sindy_ae_config
from .schemas import (
    # Enums
    Activation, Initialization, LayerType, ComponentType,
    # Model configs
    MLPConfig, SINDyConfig, SINDyAEConfig,
    # Training configs  
    LossWeights, TrainSettings,
    # Auxiliary configs (for run_train.py style)
    InputParams, SINDyParams, FSQParams, TrainingParams,
    ODEDataConfig, SINDyAEConfigAlt,
)

__all__ = [
    # Models
    'AutoEncoder', 'SINDyAutoEncoder', 'FSQAutoEncoder',
    'SINDyAE', 'SINDy', 'MLP',
    'create_sindy_ae_config',
    # Enums
    'Activation', 'Initialization', 'LayerType', 'ComponentType',
    # Configs
    'MLPConfig', 'SINDyConfig', 'SINDyAEConfig',
    'LossWeights', 'TrainSettings',
    'InputParams', 'SINDyParams', 'FSQParams', 'TrainingParams',
    'ODEDataConfig', 'SINDyAEConfigAlt',
]
