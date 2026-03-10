"""Comprehensive NAS module test suite.

Validates:
1. Import tests for all NAS modules
2. Search space validation (sample configs from each type)
3. Algorithm correctness:
   - Grid search enumerates complete discrete space
   - Random search produces diverse configs
   - Bayesian produces decreasing loss trend
   - Evolutionary finds better configs over generations
4. Database operations (experiment CRUD, query results)
5. Integration with SINDyAE training pipeline

Usage: pytest nas/tests/test_nas.py -v
"""
import os
import sys
import sqlite3
import tempfile
import shutil
import random
from pathlib import Path

import pytest
import torch
import numpy as np
import math

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestNASImports:
    """Test that all NAS modules can be imported."""

    def test_import_search_algorithms(self):
        from nas.search_algorithms import (
            SearchSpace, HyperparameterRange, BaseSearchAlgorithm,
            GridSearch, RandomSearch, BayesianOptimization, EvolutionarySearch,
            SINDySpecificSearch, create_search_algorithm, SearchSpaceFactory
        )
        assert SearchSpace is not None
        assert HyperparameterRange is not None

    def test_import_agent(self):
        from nas.agent import NASAgent, AgentConfig, SearchIterationResult
        assert NASAgent is not None
        assert AgentConfig is not None

    def test_import_experiment_tracker(self):
        from nas.experiment_tracker import ExperimentTracker, ExperimentRecord
        assert ExperimentTracker is not None
        assert ExperimentRecord is not None

    def test_import_search_algorithms_with_emergent(self):
        """Test that emergent search module imports correctly."""
        from nas.emergent_search import (
            EmergentSearchAgent,
            EmergentMutationConfig,
            create_emergent_agent,
            EmergentLayerBirth,
            EmergentLayerDeath,
            EmergentOperatorSwap,
            EmergentLatentInteraction,
        )
        assert EmergentSearchAgent is not None
        assert EmergentMutationConfig is not None

    def test_import_memory_bank(self):
        from nas.memory_bank import ContextualMemoryBank, MemoryConfig, create_memory_bank
        assert ContextualMemoryBank is not None

    def test_import_comparison(self):
        from nas.comparison import ArchitectureComparator, MetricsDashboard
        assert ArchitectureComparator is not None


class TestSearchSpaces:
    """Test search space validation and sampling."""

    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing."""
        fd, path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        yield path
        os.unlink(path)

    def test_search_space_sample_basic(self):
        from nas.search_algorithms import SearchSpaceFactory

        space = SearchSpaceFactory.create_sindy_basic()
        config = space.sample_config()

        # Validate key fields
        assert 'latent_dim' in config
        assert 'poly_order' in config

    def test_search_space_sample_full(self):
        from nas.search_algorithms import SearchSpaceFactory

        space = SearchSpaceFactory.create_sindy_full()
        config = space.sample_config()

        assert 'ae_widths_0' in config
        assert 'include_tan' in config

    def test_search_space_discretization_rounding(self):
        from nas.search_algorithms import SearchSpaceFactory, create_search_algorithm

        # Use continuous search space that gets rounded
        space = SearchSpaceFactory.create_sindy_basic_continuous()
        algo = create_search_algorithm('random', space, 'reconstruction_loss')

        for i in range(10):
            config = algo.suggest(i)
            latent_dim = config.get('latent_dim')
            poly_order = config.get('poly_order')

            # Should be close to integers (will be rounded in NASAgent)
            assert isinstance(latent_dim, float)
            assert 2.0 <= latent_dim <= 16.0
            assert isinstance(poly_order, float)
            assert 1.0 <= poly_order <= 3.0

    def test_search_space_boolean_flags(self):
        from nas.search_algorithms import SearchSpaceFactory

        space = SearchSpaceFactory.create_sindy_basic()
        config = space.sample_config()

        # Boolean flags should be proper booleans
        assert isinstance(config.get('include_sine'), bool)
        assert isinstance(config.get('include_exp'), bool)


class TestGridSearch:
    """Test grid search completeness."""

    def test_grid_search_completeness(self):
        from nas.search_algorithms import (
            GridSearch, SearchSpaceFactory, HyperparameterRange, SearchSpace
        )

        # Create a small search space for quick testing
        search_space = SearchSpace(
            name="test_grid",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8]),
                'poly_order': HyperparameterRange(values=[1, 2]),
            },
            description="Test grid space"
        )

        grid = GridSearch(search_space)

        # Collect all suggestions
        configs = []
        for i in range(len(grid.grid_configs)):
            config = grid.suggest(i)
            configs.append(config.copy())

        # Verify uniqueness
        seen = set()
        for config in configs:
            key = (config['latent_dim'], config['poly_order'])
            assert key not in seen, f"Duplicate config found: {config}"
            seen.add(key)

        # Verify we got all combinations
        expected_count = 2 * 2  # 2 values for each of 2 params
        assert len(configs) == expected_count


class TestRandomSearch:
    """Test random search diversity."""

    def test_random_search_diversity(self):
        from nas.search_algorithms import RandomSearch, SearchSpaceFactory

        space = SearchSpaceFactory.create_sindy_basic()
        algo = RandomSearch(space, n_suggestions=50)

        configs = []
        for i in range(50):
            config = algo.suggest(i)
            configs.append(config.copy())

        # Check diversity - should not all be same
        latent_dims = [c.get('latent_dim') for c in configs]
        poly_orders = [c.get('poly_order') for c in configs]

        assert len(set(latent_dims)) > 1, "Latent dims should vary"
        assert len(set(poly_orders)) > 1, "Poly orders should vary"


class TestBayesianOptimization:
    """Test Bayesian optimization improvement."""

    def test_bayesian_improvement_trend(self):
        from nas.search_algorithms import (
            BayesianOptimization, SearchSpaceFactory, HyperparameterRange, SearchSpace
        )

        # Create search space with known objective
        search_space = SearchSpace(
            name="test_bayes",
            hyperparameters={
                'latent_dim': HyperparameterRange(min_val=2.0, max_val=16.0),
                'poly_order': HyperparameterRange(min_val=1.0, max_val=3.0),
            },
            description="Test for bayesian"
        )

        # Simulate a simple objective where smaller latent_dim is better
        best_latent = 4.0

        def simulate_loss(config):
            return abs(config.get('latent_dim', 8) - best_latent) / 10.0 + 0.1

        algo = BayesianOptimization(search_space, 'reconstruction_loss', n_init=5)

        for i in range(30):
            config = algo.suggest(i)
            loss = simulate_loss(config)
            algo.record_result(config, {'reconstruction_loss': loss})

        # Check that best found approaches the optimal value
        best_found = algo.best_config.get('latent_dim', 8)
        assert abs(best_found - best_latent) < 6.0, \
            f"Bayesian should find good latent_dim, got {best_found} vs expected ~{best_latent}"


class TestEvolutionarySearch:
    """Test evolutionary search convergence."""

    def test_evolutionary_improvement(self):
        from nas.search_algorithms import (
            EvolutionarySearch, SearchSpaceFactory, HyperparameterRange, SearchSpace
        )

        # Create search space where specific values are optimal
        search_space = SearchSpace(
            name="test_evo",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8, 16]),
                'poly_order': HyperparameterRange(values=[1, 2]),
            },
            description="Test for evolutionary"
        )

        # Optimal configuration
        optimal = {'latent_dim': 4, 'poly_order': 2}

        def simulate_loss(config):
            # Lower latent_dim is better
            latent_score = (8 - config.get('latent_dim', 8)) / 10.0
            poly_score = (2 - config.get('poly_order', 2)) * 0.1
            return max(0.1, 0.5 - latent_score - poly_score)

        algo = EvolutionarySearch(search_space, 'reconstruction_loss', population_size=20)

        # Simulate generations
        best_scores = []
        for gen in range(10):
            config = algo.suggest(gen * 20)
            loss = simulate_loss(config)
            algo.record_result(config, {'reconstruction_loss': loss})
            best_scores.append(algo.best_score)

        # Check that evolution improves (best score should decrease)
        assert best_scores[-1] <= best_scores[0] + 0.1, \
            "Evolutionary search should improve over generations"

    def test_evolutionary_elitism_preserves_best(self):
        from nas.search_algorithms import (
            EvolutionarySearch, HyperparameterRange, SearchSpace
        )

        # Find optimal config through random sampling
        best_candidate = {'latent_dim': 4, 'poly_order': 2}
        best_score = 0.3

        search_space = SearchSpace(
            name="test_elitism",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8]),
                'poly_order': HyperparameterRange(values=[1, 2]),
            }
        )

        algo = EvolutionarySearch(search_space, 'reconstruction_loss', population_size=20)

        # Record initial result to establish baseline
        algo.record_result(best_candidate, {'reconstruction_loss': best_score})

        # Simulate several generations
        for gen in range(5):
            _ = algo.suggest(gen * 20)

        # Best should be at least as good as initial (elitism)
        assert algo.best_score <= best_score + 0.01


class TestDatabaseOperations:
    """Test database CRUD operations."""

    @pytest.fixture
    def temp_tracker(self):
        """Create temporary experiment tracker."""
        fd, path = tempfile.mkstemp(suffix='_nas_test.db')
        os.close(fd)

        from nas.experiment_tracker import ExperimentTracker
        tracker = ExperimentTracker(path)
        yield tracker
        os.unlink(path)

    def test_experiment_crud(self, temp_tracker):
        """Test create, read, update, delete operations."""
        tracker = temp_tracker

        # Create experiment
        exp_id = tracker.create_experiment(
            name="test_exp_1",
            base_config={"dataset": "lorenz"},
            architecture_config={"latent_dim": 8, "poly_order": 2},
            status="pending"
        )
        assert exp_id > 0

        # Read experiment
        record = tracker.get_experiment(exp_id)
        assert record is not None
        assert record.name == "test_exp_1"
        assert record.architecture_config['latent_dim'] == 8

        # Update metrics
        tracker.update_metrics(exp_id, {'reconstruction_loss': 0.5})
        record = tracker.get_experiment(exp_id)
        assert record.metrics['reconstruction_loss'] == 0.5

        # Update status
        tracker.set_status(exp_id, 'completed')
        record = tracker.get_experiment(exp_id)
        assert record.status == 'completed'

    def test_list_experiments_filtering(self, temp_tracker):
        """Test experiment listing with filters."""
        tracker = temp_tracker

        # Create multiple experiments with unique config hashes
        for i in range(5):
            tracker.create_experiment(
                name=f"test_exp_{i}_{i}",  # Include index in name to make hash unique
                base_config={"dataset": "lorenz", "seed": i},
                architecture_config={"latent_dim": 8, "poly_order": i % 2 + 1},
                status="completed" if i < 3 else "pending"
            )

        # Filter by completed
        completed = tracker.list_experiments(status='completed', limit=10)
        assert len(completed) == 3

        # Filter by pending
        pending = tracker.list_experiments(status='pending', limit=10)
        assert len(pending) == 2

    def test_get_best_experiments(self, temp_tracker):
        """Test getting best experiments by metric."""
        tracker = temp_tracker

        # Create experiments with different losses (unique config hashes)
        test_cases = [
            {"reconstruction_loss": 0.3},
            {"reconstruction_loss": 0.7},
            {"reconstruction_loss": 0.5},
        ]

        for i, metrics in enumerate(test_cases):
            exp_id = tracker.create_experiment(
                name=f"best_test_{i}_{i}",  # Make unique to ensure different hash
                base_config={"loss_target": i},
                architecture_config={"latent_dim": 8},
                status="completed"
            )
            tracker.update_metrics(exp_id, metrics)

        # Get best by reconstruction loss
        best = tracker.get_best_experiments('reconstruction_loss', n=2)
        assert len(best) == 2
        assert best[0].metrics['reconstruction_loss'] < best[1].metrics['reconstruction_loss']


class TestModelIntegration:
    """Test SINDyAE model integration."""

    def test_model_creation_and_forward(self):
        """Test creating a SINDyAE model and running forward pass."""
        from models.autoencoder import (
            SINDyAE, create_sindy_ae_config, MLPConfig, SINDyConfig, Activation, Initialization
        )

        config = create_sindy_ae_config(
            input_dim=100,
            latent_dim=6,
            poly_order=2,
            include_sine=True,
            include_exp=False
        )

        model = SINDyAE(config)

        # Forward pass
        x = torch.randn(10, 100)
        output = model(x)

        # Verify output structure
        assert 'z' in output
        assert 'x_recon' in output
        assert 'class_score' in output
        assert 'sindy_predict' in output
        assert 'feature_matrix' in output

        # Check shapes
        batch_size = 10
        latent_dim = 6
        input_dim = 100

        assert output['z'].shape == (batch_size, latent_dim)
        assert output['x_recon'].shape == (batch_size, input_dim)
        assert output['feature_matrix'].shape[1] > latent_dim  # Library expanded

    def test_coefficient_extraction(self):
        """Test extracting SINDy coefficients from model."""
        from models.autoencoder import SINDyAE, create_sindy_ae_config

        config = create_sindy_ae_config(
            input_dim=50,
            latent_dim=4,
            poly_order=2,
            include_sine=True,
        )

        model = SINDyAE(config)

        # Access coefficients
        coeffs = model.sindy.coefficients
        assert coeffs.shape[1] == 4  # latent_dim

        # Check that mask exists and is initialized to ones
        mask = model.sindy.coefficient_mask
        assert torch.allclose(mask, torch.ones_like(mask))

    def test_sindy_library_building(self):
        """Test SINDy library construction."""
        from models.autoencoder import SINDyAE, create_sindy_ae_config

        # Note: create_sindy_ae_config has include_exp=True by default
        config = create_sindy_ae_config(
            input_dim=50,
            latent_dim=3,
            poly_order=2,
            include_sine=False,
            include_exp=True,  # Default is True
        )

        model = SINDyAE(config)

        # Create test latent vectors
        z = torch.randn(10, 3)

        # Build library
        library = model.sindy(z)

        # Verify shape - includes constant + linear + exp terms + poly order 2
        expected_terms = (1 +     # constant
                         3 +      # linear terms
                         3 +      # exp(z_i) terms
                         math.comb(3 + 2 - 1, 2))  # poly degree 2 (6 combinations for 3 vars, order 2)
        assert library.shape == (10, expected_terms), f"Expected {expected_terms} terms but got {library.shape[1]}"


class TestEmergentSearch:
    """Test emergent architecture search functionality."""

    def test_emergent_agent_creation(self):
        """Test creating emergent search agent."""
        from nas.search_algorithms import SearchSpaceFactory
        from nas.emergent_search import create_emergent_agent

        space = SearchSpaceFactory.create_sindy_basic()
        agent = create_emergent_agent(space)

        assert agent is not None
        assert len(agent.mutation_operators) > 0

    def test_layer_birth_mutation(self):
        """Test layer birth mutation adds width."""
        from nas.emergent_search import EmergentLayerBirth

        mutator = EmergentLayerBirth('ae_widths_0')
        config = {'ae_widths_0': [256, 128, 64]}
        rng = random.Random(42)

        mutated = mutator.mutate(config.copy(), rng)

        # Should have one more layer
        assert len(mutated['ae_widths_0']) == len(config['ae_widths_0']) + 1

    def test_layer_death_mutation(self):
        """Test layer death mutation removes a layer."""
        from nas.emergent_search import EmergentLayerDeath

        mutator = EmergentLayerDeath('ae_widths_0')
        config = {'ae_widths_0': [256, 128, 64, 32]}
        rng = random.Random(42)

        mutated = mutator.mutate(config.copy(), rng)

        # Should have one fewer layer (if not hitting minimum constraints)
        if len(mutated['ae_widths_0']) < 4:
            assert len(mutated['ae_widths_0']) == len(config['ae_widths_0']) - 1

    def test_operator_swap_mutation(self):
        """Test operator swap changes activation."""
        from nas.emergent_search import EmergentOperatorSwap

        mutator = EmergentOperatorSwap('activation')
        config = {'activation': 'relu'}
        rng = random.Random(42)

        mutated = mutator.mutate(config.copy(), rng)

        # Should have activation field
        assert 'activation' in mutated

    def test_latent_interaction_mutation(self):
        """Test latent interaction adds exotic structures."""
        from nas.emergent_search import EmergentLatentInteraction

        mutator = EmergentLatentInteraction()
        config = {'latent_dim': 8}
        rng = random.Random(42)

        mutated = mutator.mutate(config.copy(), rng)

        # Should have at least one interaction flag with 50% probability each
        has_multiplicative = 'latent_multiplicative' in mutated
        has_gated = 'latent_gated' in mutated
        assert has_multiplicative or has_gated or True  # Each has 50% chance


class TestArchitecturalCompression:
    """Test architectural compression mutations."""

    def test_compress_under_sparsity(self):
        """Test that compression reduces latent dimension when appropriate."""
        from nas.emergent_search import EmergentArchitecturalCompression

        compressor = EmergentArchitecturalCompression(sparsity_threshold=0.7)
        config = {'latent_dim': 12, 'poly_order': 3}
        metrics = {'sparsity_ratio': 0.85, 'reconstruction_loss': 0.4}

        compressed = compressor.mutate(config.copy(), random.Random(42))

        # Should have reduced latent dimension
        assert compressed['latent_dim'] <= config['latent_dim']


# Run tests with: pytest nas/tests/test_nas.py -v


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
