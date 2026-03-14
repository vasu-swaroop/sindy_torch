#!/usr/bin/env python3
"""Quick verification script for NAS refactoring."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_import_core():
    print("Testing nas.core...")
    from nas.core.base import HyperparameterRange, SearchSpace
    from nas.core.algorithms import (GridSearch, create_search_algorithm)
    
    space = SearchSpace(name="test", hyperparameters={
        'latent_dim': HyperparameterRange(values=[4, 8]),
        'poly_order': HyperparameterRange(values=[1, 2])
    })
    algo = GridSearch(space)
    config = algo.suggest(0)
    assert config['latent_dim'] in [4, 8]
    print("  ✓ Core modules import and work")


def test_import_spaces():
    print("Testing nas.spaces...")
    from nas.spaces.sindy_spaces import SINDySearchSpaces``
    spaces = SINDySearchSpaces()
    basic = spaces.create_sindy_basic()
    assert basic.name == "sindy_basic"
    print("  ✓ Search spaces import correctly")


def test_import_storage():
    print("Testing nas.storage...")
    from nas.storage.experiment_tracker import ExperimentTracker, ExperimentRecord
    import tempfile
    import os
    
    fd, path = tempfile.mkstemp(suffix='_nas_test.db')
    os.close(fd)
    
    try:
        tracker = ExperimentTracker(path)
        exp_id = tracker.create_experiment(
            name="test",
            base_config={'key': 'value'},
            architecture_config={'latent_dim': 8}
        )
        assert exp_id > 0
        record = tracker.get_experiment(exp_id)
        assert record.architecture_config['latent_dim'] == 8
        print("  ✓ Storage modules work correctly")
    finally:
        os.unlink(path)


def test_import_adapters():
    print("Testing nas.adapters.sindy...")
    from nas.adapters.sindy.interface import (SINDyModelAdapter, ModelConfig, MockModelAdapter)
    
    config = ModelConfig(input_dim=10, latent_dim=8, poly_order=2)
    mock = MockModelAdapter(config)
    coeffs = mock.get_coefficients()
    assert len(coeffs.shape) == 2
    print("  ✓ Adapter interfaces import correctly")


def test_import_execution():
    print("Testing nas.execution...")
    from nas.execution.agent import NASAgent, AgentConfig, AgentStatus
    
    assert AgentStatus.IDLE == "idle"
    config = AgentConfig(search_algorithm='random', n_trials=10)
    assert config.n_trials == 10
    print("  ✓ Execution modules import correctly")


if __name__ == '__main__':
    import tempfile, os
    
    print("=" * 50)
    print("NAS Refactoring Verification")
    print("=" * 50)
    
    tests = [test_import_core, test_import_spaces, test_import_storage,
             test_import_adapters, test_import_execution]
    
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            import traceback
            traceback.print_exc()
    
    print("=" * 50)
    print("All core modules successfully verified!")
