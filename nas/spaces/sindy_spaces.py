"""Standard SINDy architecture search spaces.

Provides pre-defined search spaces for common SINDy NAS use cases:
- Basic latent dimension and polynomial order exploration
- Full architecture search including autoencoder widths
- Classification head optimization
"""

from ..core.base import SearchSpace, HyperparameterRange


class SINDySearchSpaces:
    """Factory class for creating standard SINDy search spaces."""

    @staticmethod
    def create_sindy_basic() -> SearchSpace:
        """Basic SINDy architecture search space.

        Focuses on the most impactful hyperparameters for SINDy discoverability:
        - latent_dim: Determines model complexity vs interpretability tradeoff
        - poly_order: SINDy library polynomial degree
        - include_sine/exp: Nonlinear basis function flags

        Returns:
            SearchSpace instance with basic configuration
        """
        return SearchSpace(
            name="sindy_basic",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8, 16]),
                'poly_order': HyperparameterRange(values=[1, 2]),
                'include_sine': HyperparameterRange(values=[True, False]),
                'include_exp': HyperparameterRange(values=[True, False])
            },
            description="Basic SINDy architecture exploration"
        )

    @staticmethod
    def create_sindy_basic_continuous() -> SearchSpace:
        """SINDy search space with continuous hyperparameters.

        Designed for Bayesian/evolutionary search algorithms that benefit
        from continuous parameter spaces. Parameters are sampled as floats
        and rounded before training.

        Returns:
            SearchSpace instance with continuous parameters
        """
        return SearchSpace(
            name="sindy_basic_continuous",
            hyperparameters={
                'latent_dim': HyperparameterRange(min_val=2.0, max_val=16.0),
                'poly_order': HyperparameterRange(min_val=1.0, max_val=3.0),
                'include_sine': HyperparameterRange(values=[True, False]),
                'include_exp': HyperparameterRange(values=[True, False])
            },
            description="Continuous SINDy search for Bayesian/evolutionary optimization"
        )

    @staticmethod
    def create_sindy_full() -> SearchSpace:
        """Full SINDy search space with architecture parameters.

        Explores encoder/decoder architectures alongside SINDy parameters:
        - Network widths for each hidden layer (log-scale search)
        - All nonlinear basis functions
        - Higher polynomial orders

        Returns:
            SearchSpace instance with full configuration
        """
        return SearchSpace(
            name="sindy_full",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8, 12, 16]),
                'poly_order': HyperparameterRange(values=[1, 2, 3]),
                'ae_widths_0': HyperparameterRange(min_val=32, max_val=256, log_scale=True),
                'ae_widths_1': HyperparameterRange(min_val=16, max_val=128, log_scale=True),
                'include_sine': HyperparameterRange(values=[True, False]),
                'include_exp': HyperparameterRange(values=[True, False]),
                'include_tan': HyperparameterRange(values=[True, False])
            },
            description="Full SINDy architecture exploration with network widths"
        )

    @staticmethod
    def create_classification_sindy() -> SearchSpace:
        """Search space for SINDy with classification head.

        For tasks where the latent representation should also learn
        discriminative features for classification alongside discoverability.

        Returns:
            SearchSpace instance with classification parameters
        """
        return SearchSpace(
            name="classification_sindy",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8, 16]),
                'classifier_widths_0': HyperparameterRange(values=[4, 8, 16]),
                'poly_order': HyperparameterRange(values=[1, 2]),
                'class_wt': HyperparameterRange(min_val=0.1, max_val=10.0, log_scale=True)
            },
            description="SINDy architecture with classification head optimization"
        )

    @staticmethod
    def create_emergent_basic() -> SearchSpace:
        """Emergent search space for non-standard architectures.

        Designed for emergent architecture search that explores:
        - Dynamic layer counts (birth/death)
        - Nonlinear activation functions (sin, exp, tanh variants)
        - Skip connections and gated structures

        Returns:
            SearchSpace instance for emergent architecture exploration
        """
        return SearchSpace(
            name="emergent_basic",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8, 12, 16]),
                'poly_order': HyperparameterRange(values=[1, 2, 3]),
                'ae_widths_0': HyperparameterRange(min_val=32, max_val=512, log_scale=True),
                'ae_num_layers': HyperparameterRange(values=[1, 2, 3, 4]),
                'include_sine': HyperparameterRange(values=[True, False]),
                'include_exp': HyperparameterRange(values=[True, False]),
                'activation_type': HyperparameterRange(values=['tanh', 'sin', 'exp', 'relu']),
            },
            description="Emergent SINDy architecture with dynamic layer counts"
        )


# Alias for backward compatibility
SearchSpaceFactory = SINDySearchSpaces
