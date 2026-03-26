#!/usr/bin/env python3
"""Quick start script for running NAS with learned experience.

This script integrates the intelligent search agent with actual SINDy training.
Use this to run experiments where the agent learns from past trials and makes
smarter recommendations over time.

Usage:
    python run_intelligent_nas.py --trials 10 --dataset pendulum --use-learning
"""
import argparse
import sys
import os
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nas.agent import NASAgent, AgentConfig
from nas.search_algorithms import SearchSpaceFactory


def run_intelligent_nas():
    """Run Neural Architecture Search with learned experience."""

    parser = argparse.ArgumentParser(description="Run Intelligent NAS for SINDyAE")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials to run")
    parser.add_argument(
        "--dataset",
        type=str,
        default="pendulum",
        choices=["pendulum", "duffing", "lotka_volterra"],
        help="Dataset type for SINDy training"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="random",
        choices=["random", "grid", "bayesian", "evolutionary"],
        help="Search algorithm to use"
    )
    parser.add_argument(
        "--search-space",
        type=str,
        default="sindy_basic",
        choices=["sindy_basic", "sindy_full", "classification_sindy"],
        help="NAS search space configuration"
    )
    parser.add_argument(
        "--use-learning",
        action="store_true",
        default=True,
        help="Enable intelligent learning from past trials"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without actual training (for quick testing)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="nas_results",
        help="Output directory for results"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("INTELLIGENT NAS - SINDyAE Architecture Search")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Trials: {args.trials}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Algorithm: {args.algorithm}")
    print(f"  Search Space: {args.search_space}")
    print(f"  Learning Enabled: {args.use_learning}")
    print(f"  Dry Run: {args.dry_run}")
    print("=" * 70 + "\n")

    # Create search space based on type
    if args.search_space == "sindy_basic":
        search_space = SearchSpaceFactory.create_sindy_basic()
    elif args.search_space == "sindy_full":
        search_space = SearchSpaceFactory.create_sindy_full()
    elif args.search_space == "classification_sindy":
        search_space = SearchSpaceFactory.create_classification_sindy()
    else:
        raise ValueError(f"Unknown search space: {args.search_space}")

    # Configure agent
    config = AgentConfig(
        search_algorithm=args.algorithm,
        n_trials=args.trials,
        objective_metric="reconstruction_loss",
        dataset_name=args.dataset,
        dry_run=args.dry_run,
        seed=42  # For reproducibility
    )

    # Create agent - enable intelligent learning if requested
    enable_learning = args.use_learning and not args.dry_run
    agent = NASAgent(
        search_space=search_space,
        config=config,
        script_dir=os.path.dirname(os.path.abspath(__file__)),
        enable_intelligent_search=enable_learning
    )

    print(f"\nStarting search with {args.trials} trials...\n")

    start_time = datetime.now()

    # Run the search
    for result in agent.run(
        max_trials=args.trials,
        use_actual_training=not args.dry_run,
        enable_intelligent_recording=enable_learning
    ):
        trial_num = result.trial_id + 1

        if (trial_num % 3 == 0) or trial_num <= 3:
            print(f"Trial {trial_num}/{args.trials}:")
            print(f"  Config: latent_dim={result.config.get('latent_dim')}, "
                  f"poly_order={result.config.get('poly_order')}")
            print(f"  Recon Loss: {result.metrics.get('reconstruction_loss', 'N/A'):.4f}")

    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    print("\n" + "=" * 70)
    print("SEARCH COMPLETE")
    print("=" * 70)

    # Print best configuration found
    best_config = agent.get_best_config()
    if best_config:
        print(f"\nBest Configuration Found:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")
    else:
        print("\nNo successful trials completed.")

    # Print summary
    summary = agent.get_results_summary()
    if summary:
        print("\nSearch Statistics:")
        print(f"  Total trials: {summary['total_trials']}")
        print(f"  Best reconstruction loss: {summary['best_score']:.4f}")
        if 'metrics_summary' in summary:
            for metric, stats in summary['metrics_summary'].items():
                if isinstance(stats, dict) and 'mean' in stats:
                    print(f"  Avg {metric}: {stats['mean']:.4f}")

    # Print learning summary if enabled
    if enable_learning and agent.memory_bank:
        print("\nLearning Summary:")
        context_summaries = agent.memory_bank.get_pattern_summary()
        for pattern in context_summaries[:3]:
            print(f"  Pattern: {pattern['pattern_signature']} "
                  f"(experiments: {pattern['experiment_count']})")

    print(f"\nElapsed time: {elapsed:.1f} seconds")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_intelligent_nas()
