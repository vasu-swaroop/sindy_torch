#!/usr/bin/env python3
"""Example usage of NAS with actual training integration.

This script demonstrates how to run Neural Architecture Search on SINDy models
with real training execution.
"""
import os
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nas.agent import NASAgent, AgentConfig, SearchSpaceFactory
from nas.search_algorithms import create_search_algorithm


def run_nas_example(n_trials=5, use_actual_training=False):
    """Run a NAS example with optional actual training.

    Args:
        n_trials: Number of trials to run
        use_actual_training: If True, runs real SINDy training; if False uses simulations
    """

    print("\n" + "=" * 70)
    print("SINDy Neural Architecture Search - Example")
    print("=" * 70)

    # Step 1: Define search space
    print("\n[Step 1] Defining search space...")
    if use_actual_training:
        search_space = SearchSpaceFactory.create_sindy_basic()
    else:
        # Quick test with minimal search space for simulation
        from nas.search_algorithms import SearchSpace, HyperparameterRange
        search_space = SearchSpace(
            name="quick_test",
            hyperparameters={
                'latent_dim': HyperparameterRange(values=[4, 8]),
                'poly_order': HyperparameterRange(values=[1, 2]),
            },
            description="Quick test search space"
        )

    print(f"Search space: {search_space.name}")
    print(f"Hyperparameters: {list(search_space.hyperparameters.keys())}")

    # Step 2: Configure agent
    print("\n[Step 2] Configuring NAS agent...")
    config = AgentConfig(
        search_algorithm='random',
        n_trials=n_trials,
        objective_metric='reconstruction_loss',
        dataset_name='pendulum',
        dry_run=not use_actual_training  # If not using actual training, set dry_run=True
    )

    print(f"Search algorithm: {config.search_algorithm}")
    print(f"Number of trials: {config.n_trials}")
    print(f"Using actual training: {use_actual_training}")

    # Step 3: Create and run agent
    print("\n[Step 3] Starting NAS execution...")
    script_dir = str(Path(__file__).parent.parent)
    agent = NASAgent(search_space, config, script_dir=script_dir)

    results = []
    for result in agent.run(max_trials=n_trials, use_actual_training=use_actual_training):
        print(f"\n{'='*50}")
        print(f"Trial {result.trial_id}: {result.status}")
        print(f"Config: latent_dim={result.config.get('latent_dim')}, poly_order={result.config.get('poly_order')}")
        print(f"Reconstruction loss: {result.metrics.get('reconstruction_loss', 'N/A'):.4f}")
        print(f"Sparsity ratio: {result.metrics.get('sparsity_ratio', 'N/A'):.2%}")

        results.append(result)

    # Step 4: Analyze results
    print("\n" + "=" * 70)
    print("[Step 4] Analysis Results")
    print("=" * 70)

    best_config = agent.get_best_config()
    if best_config:
        print(f"\nBest configuration found:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")

    summary = agent.get_results_summary()
    print("\nResults Summary:")
    print(json.dumps(summary, indent=2))

    return agent, results


def run_full_session_with_analysis(n_trials=10):
    """Run a complete NAS session with Pareto analysis."""

    print("\n" + "=" * 70)
    print("Complete NAS Session with Analysis")
    print("=" * 70)

    # Create search space and agent (simulated for speed)
    from nas.experiment_tracker import ExperimentTracker
    from nas.comparison import ArchitectureComparator, MetricsDashboard

    # Use simulated trials first to populate tracker
    basic_space = SearchSpaceFactory.create_sindy_basic()
    config = AgentConfig(
        search_algorithm='random',
        n_trials=n_trials,
        objective_metric='reconstruction_loss',
        dry_run=True  # Simulate for this example
    )

    agent = NASAgent(basic_space, config)

    print("\n[Running simulated trials for demonstration]...")
    for result in agent.run(max_trials=n_trials, use_actual_training=False):
        pass  # Just collect results

    # Now analyze
    print("\n[Analyzing results with Pareto front...]")
    tracker = agent.tracker
    comparator = ArchitectureComparator(tracker)
    dashboard = MetricsDashboard(comparator)

    pareto_result = comparator.compare_sparsity_vs_accuracy()
    print(f"\nPareto-optimal configurations found: {len(pareto_result['pareto_front'])}")

    # Generate report
    report = dashboard.generate_summary_report()
    print("\n" + report)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run NAS example with SINDy training')
    parser.add_argument('--n', type=int, default=5, help='Number of trials')
    parser.add_argument('--real-training', action='store_true',
                       help='Use actual SINDy training instead of simulation')

    args = parser.parse_args()

    if args.real_training:
        print("WARNING: This will run REAL training which takes time!")
        response = input("Continue with actual training? (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled.")
            sys.exit(0)
        agent, results = run_nas_example(n_trials=args.n, use_actual_training=True)
    else:
        # Quick simulation demo
        agent, results = run_nas_example(n_trials=min(args.n, 5), use_actual_training=False)
