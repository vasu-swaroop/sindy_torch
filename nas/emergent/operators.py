"""Emergent mutation operators for non-traditional NAS.

Implements operators for discovering unconventional architectures:
- Layer birth/death (adding/removing hidden layers)
- Operator swaps (changing activation functions dynamically)
- Latent interactions (multiplicative, gated structures)
- Architectural compression (reducing under sparsity pressure)
"""
import random
import math
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass


@dataclass
class EmergentMutationConfig:
    """Configuration for emergent mutations."""
    layer_birth_rate: float = 0.2      # Probability of layer birth mutation
    layer_death_rate: float = 0.15     # Probability of layer death mutation
    operator_swap_rate: float = 0.25   # Probability of swapping operators
    latent_interaction_rate: float = 0.1  # Probability of latent structure changes
    compression_rate: float = 0.1      # Probability of architectural compression


class EmergentMutationOperator(ABC):
    """Abstract base class for emergent mutation operators."""

    @abstractmethod
    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Apply mutation to a configuration.

        Args:
            config: Current hyperparameter configuration
            rng: Random number generator for reproducibility

        Returns:
            Mutated configuration
        """
        pass

    def validate(self, config: Dict[str, Any]) -> bool:
        """Check if mutation produces valid architecture."""
        return True


class EmergentLayerBirth(EmergentMutationOperator):
    """Add a new hidden layer to the network.

    Mutations:
    - Increases ae_widths depth
    - Adds a new intermediate width between existing layers
    """

    def __init__(self, component_name: str = 'ae_widths_0'):
        self.component_name = component_name

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Add a layer by splitting an existing width range.

        Example: [256, 64] becomes [256, 128, 64]
        """
        if self.component_name not in config:
            return config

        widths = list(config[self.component_name])
        if len(widths) >= 8:  # Maximum depth limit
            return config

        # Choose a position to insert new layer
        split_idx = rng.randint(0, len(widths) - 1)

        # New width is geometric mean of neighbors
        if split_idx > 0:
            parent_width = widths[split_idx - 1]
        else:
            parent_width = config.get('input_dim', 1024)

        if split_idx < len(widths) - 1:
            child_width = widths[split_idx + 1]
        else:
            latent_dim = config.get('latent_dim', 8)
            child_width = min(4, latent_dim * 2)

        new_width = int(math.sqrt(parent_width * child_width))
        new_width = max(4, new_width)  # Minimum width

        new_widths = widths[:split_idx + 1] + [new_width] + widths[split_idx + 1:]
        config[self.component_name] = new_widths
        return config

    def validate(self, config: Dict[str, Any]) -> bool:
        """Validated mutation ensures non-increasing widths."""
        if self.component_name not in config:
            return True
        widths = config[self.component_name]
        for i in range(len(widths) - 1):
            if widths[i] < widths[i + 1]:
                return False
        return True


class EmergentLayerDeath(EmergentMutationOperator):
    """Remove redundant layers from the network.

    Mutations:
    - Removes narrowest hidden layer
    - Merges two consecutive layers into one
    """

    def __init__(self, component_name: str = 'ae_widths_0'):
        self.component_name = component_name

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Remove a layer to compress architecture."""
        if self.component_name not in config:
            return config

        widths = list(config[self.component_name])
        if len(widths) <= 2:  # Minimum 2 hidden layers
            return config

        # Find narrowest layer that's not too small
        candidates = []
        for i, w in enumerate(widths):
            if w > 8 and (i == 0 or widths[i - 1] > w * 2):
                candidates.append((w, i))

        if not candidates:
            return config

        # Remove narrowest viable layer
        _, remove_idx = min(candidates, key=lambda x: x[0])
        del widths[remove_idx]

        config[self.component_name] = widths
        return config


class EmergentOperatorSwap(EmergentMutationOperator):
    """Swap activation functions/operators in the network.

    Candidate operators include: relu, tanh, sigmoid, sin, exp, etc.
    """

    OPERATORS = ['relu', 'tanh', 'sigmoid', 'elu', 'gelu',
                 'sin', 'cos', 'exp', 'log', 'reciprocal',
                 'square', 'cube', 'identity']

    def __init__(self, component_name: str = 'ae_widths_0'):
        self.component_name = component_name

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Swap current activation for another operator."""
        current_activation = config.get('activation', 'relu')
        candidates = [op for op in self.OPERATORS if op != current_activation]
        new_operator = rng.choice(candidates)

        # Update widths to ensure compatibility with swap
        config['ae_widths_1'] = list(config.get('ae_widths_1', [64, 32]))
        config['activation'] = new_operator
        return config


class EmergentLatentInteraction(EmergentMutationOperator):
    """Introduce exotic latent space interactions.

    Interaction types:
    - Multiplicative: z_3 = z_1 * z_2 (element-wise)
    - Gated: z_3 = z_1 * sigmoid(z_2)
    - Coupled dynamics with product terms
    """

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Add latent interaction flags to configuration."""
        if rng.random() < 0.5:
            config['latent_multiplicative'] = True
            config['latent_interactions'] = 'multiplicative'

        if rng.random() < 0.5:
            config['latent_gated'] = True
            config['latent_interactions'] = 'gated'

        if rng.random() < 0.5:
            config['sindy_coupled_terms'] = True
            latent_dim = config.get('latent_dim', 8)
            config['coupled_latent_pairs'] = [
                (i, (i + 1) % latent_dim) for i in range(min(3, latent_dim))
            ]

        return config


class EmergentArchitecturalCompression(EmergentMutationOperator):
    """Compress architecture under sparsity pressure.

    Strategy: Remove unused capacity while preserving functionality.
    """

    def __init__(self, sparsity_threshold: float = 0.8):
        self.sparsity_threshold = sparsity_threshold

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Compress architecture based on observed sparsity."""
        current_latent = config.get('latent_dim', 8)
        current_poly = config.get('poly_order', 2)

        # Reduce latent dimension if already small
        if current_latent > 4:
            new_latent = max(4, int(current_latent * rng.uniform(0.75, 0.9)))
            config['latent_dim'] = new_latent

        # Reduce polynomial order if complexity is high
        if current_poly > 1 and rng.random() < 0.3:
            config['poly_order'] = max(1, current_poly - 1)

        return config


class EmergentSINDyLibraryMutation(EmergentMutationOperator):
    """Modify SINDy library composition dynamically.

    Mutations: Toggle basis functions (sine, exp, log), change poly order.
    """

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Modify SINDy library composition."""
        if rng.random() < 0.5 and not config.get('include_sine', False):
            config['include_sine'] = True

        if rng.random() < 0.5 and not config.get('include_exp', False):
            config['include_exp'] = True

        if rng.random() < 0.5 and not config.get('include_tan', False):
            config['include_tan'] = True

        # Randomly increase polynomial order (with cap)
        current_poly = config.get('poly_order', 2)
        if current_poly < 4 and rng.random() < 0.3:
            config['poly_order'] = min(5, current_poly + 1)

        return config


class EmergentSkipConnection(EmergentMutationOperator):
    """Add skip connections to network architecture."""

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Add skip connection structure."""
        if 'skip_connections' not in config:
            config['skip_connections'] = []

        num_layers = len(config.get('ae_widths_0', [64]))
        if num_layers > 2:
            skip_from = rng.randint(0, num_layers - 2)
            skip_to = rng.randint(skip_from + 1, num_layers)
            config['skip_connections'].append((skip_from, skip_to))

        return config


class EmergentOperatorLibrarySearch(EmergentMutationOperator):
    """Search over operator library for emergent compositions.

    Explores composed operators like sin(exp(x)), exp(sin(x)), etc.
    """

    OPERATOR_COMPOSITIONS = [
        'sin_exp', 'exp_sin', 'sin_tanh', 'tanh_sin',
        'exp_log', 'log_exp', 'sin_poly2', 'poly3_exp'
    ]

    def mutate(self, config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Introduce operator composition into search."""
        if 'operator_composition' not in config:
            config['operator_composition'] = []

        if rng.random() < 0.5:
            composition = rng.choice(self.OPERATOR_COMPOSITIONS)
            config['operator_composition'].append(composition)

        return config
