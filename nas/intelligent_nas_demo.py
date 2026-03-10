#!/usr/bin/env python3
"""Demonstration of Intelligent NAS with learned experience.

This script shows how the intelligent agent:
1. Analyzes training dynamics to understand WHY configs work/fail
2. Learns patterns from successful experiments
3. Makes recommendations for future trials
4. Forgets irrelevant experiments over time (context rot prevention)
"""
import os
import sys
import json
import random

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nas.intelligent_agent import IntelligentNASAgent, IntelligentSearchConfig
from nas.memory_bank import create_memory_bank, MemoryConfig
from nas.training_analyzer import TrainingCurveAnalyzer


def simulate_training(config: dict, trial_id: int) -> tuple:
    """Simulate training to generate realistic metrics.

    Args:
        config: Experiment configuration
        trial_id: Trial number (for reproducibility)

    Returns:
        Tuple of (epoch_metrics list, final_metrics dict)
    """
    random.seed(trial_id + int(config.get('latent_dim', 8)))

    latent_dim = config.get('latent_dim', 8)
    poly_order = config.get('poly_order', 2)
    include_sine = config.get('include_sine', False)

    # Simulate convergence characteristics based on config
    if latent_dim <= 4:
        base_convergence_rate = 0.05  # Fast convergence
    elif latent_dim <= 8:
        base_convergence_rate = 0.02
    else:
        base_convergence_rate = 0.01  # Slow

    # Base reconstruction loss (lower is better)
    if poly_order >= 2 and include_sine:
        base_recon_loss = 0.3  # Good config
    elif poly_order >= 2:
        base_recon_loss = 0.5
    else:
        base_recon_loss = 0.8

    # Add some variance
    base_recon_loss += random.uniform(-0.1, 0.2)

    # Generate epoch metrics
    n_epochs = 30
    epoch_metrics = []

    for i in range(n_epochs):
        # Exponential decay with potential plateau
        if i < 5:
            decay_factor = 1.0
        elif i < 15:
            decay_factor = base_convergence_rate * (i - 5)
        else:
            decay_factor = 0.3 + random.uniform(-0.05, 0.05)

        recon_loss = base_recon_loss * (1 - min(1.0, decay_factor / 5)) + 0.05
        sindy_loss = 0.1 * (1 - decay_factor / 10) + random.uniform(-0.01, 0.02)

        epoch_metrics.append({
            'reconstruction_loss': max(0.01, recon_loss),
            'sindy_z_loss': max(0.001, sindy_loss),
            'l1_coefficients': random.uniform(50, 150)
        })

    final_metrics = {
        'reconstruction_loss': epoch_metrics[-1]['reconstruction_loss'],
        'sindy_z_loss': epoch_metrics[-1]['sindy_z_loss'],
        'l1_coefficients': epoch_metrics[-1]['l1_coefficients'],
        'epochs_completed': n_epochs
    }

    return epoch_metrics, final_metrics


def main():
    """Run intelligent NAS demonstration."""

    print("\n" + "=" * 70)
    print("INTELLIGENT NAS DEMONSTRATION")
    print("=" * 70)
    print("\nThis demo shows how the agent:")
    print("1. Learns from training dynamics analysis")
    print("2. Builds a memory of successful configurations")
    print("3. Makes recommendations for future experiments")
    print("4. Prevents context rot through decay-based forgetting")
    print("=" * 70 + "\n")

    # Create intelligent NAS agent
    config = IntelligentSearchConfig(
        output_dir="nas_intelligent_results",
        min_experiments_for_recommendations=5,
        working_memory_capacity=20
    )

    agent = IntelligentNASAgent(config)

    # Simulate 15 trials with different configurations
    print("\n=== Running NAS Trials ===\n")

    for trial in range(15):
        # Generate random hypothesis
        hypothesis = {
            'latent_dim': random.choice([4, 8, 12, 16]),
            'poly_order': random.choice([1, 2, 3]),
            'include_sine': random.choice([True, False]),
            'include_exp': random.choice([True, False])
        }

        # Get intelligent suggestion
        suggestion = agent.suggest_next_experiment(trial, hypothesis)

        print(f"\n{'─' * 60}")
        print(f"Trial {trial + 1}/{config.min_experiments_for_recommendations + 5}")
        print(f"{'─' * 60}")
        print(f"Current hypothesis:")
        print(f"  latent_dim={hypothesis['latent_dim']}, poly_order={hypothesis['poly_order']}")
        print(f"  include_sine={hypothesis['include_sine']}")

        if trial < config.min_experiments_for_recommendations:
            print(f"\nAgent reasoning: 'Exploring broadly - not enough data yet'")
        else:
            print(f"\nAgent recommendation:")
            print(f"  Confidence: {suggestion.confidence:.2f}")
            print(f"  Reasoning: {suggestion.reasoning}")

            if suggestion.recommended_modifications:
                print(f"\n  Suggested modifications:")
                for mod in suggestion.recommended_modifications:
                    print(f"    - {mod['parameter']}: {mod['current']} → {mod['suggested']}")
                    print(f"      Reason: {mod['reason']}")

        # Simulate training
        epoch_metrics, final_metrics = simulate_training(hypothesis, trial)

        print(f"\nTraining outcome:")
        print(f"  Final reconstruction loss: {final_metrics['reconstruction_loss']:.4f}")

        # Record experiment (agent learns from this)
        agent.record_experiment(
            exp_id=f"trial_{trial}",
            config=hypothesis,
            epoch_metrics=epoch_metrics,
            final_metrics=final_metrics,
            context_name='pendulum_like'
        )

    # Print learning summary
    print("\n\n" + "=" * 70)
    print("LEARNING SUMMARY")
    print("=" * 70 + "\n")

    summary = agent.get_learning_summary()

    print(f"Total experiments explored: {summary['total_experiments_tried']}")
    print(f"Experiments successfully reused: {summary['experiments_reused']}")
    print(f"Best reconstruction loss achieved: "
          f"{summary['best_overall_trial']['reconstruction_loss']:.4f}")

    # Print top learned patterns
    if summary['context_summaries']:
        context_summary = summary['context_summaries'][0]
        print(f"\nLearned patterns in 'pendulum_like' context:")
        for i, pattern in enumerate(context_summary['learned_patterns'][:3], 1):
            print(f"\n{i}. Pattern: {pattern['pattern_signature']}")
            print(f"   Experiments with this pattern: {pattern['experiment_count']}")
            print(f"   Average reconstruction loss: {pattern['metrics_summary']['reconstruction_loss']['mean']:.4f}")
            print(f"   Success rate (< 0.5 loss): {pattern['success_rate']:.1%}")

    # Show agent insights
    print("\n" + "=" * 70)
    print("AGENT INSIGHTS (after learning from training dynamics)")
    print("=" * 70 + "\n")

    for trial_num in [2, 5, 10]:
        if trial_num < len(agent.all_trials):
            trial = agent.all_trials[trial_num]
            print(f"\nTrial {trial_num} Analysis:")
            print(f"  Config: latent_dim={trial['config'].get('latent_dim')}, "
                  f"poly_order={trial['config'].get('poly_order')}")
            print(f"  Convergence speed: {trial['insight']['convergence_speed']}")
            print(f"  Final state: {trial['insight']['final_state']}")
            print(f"  Training quality score: {trial['insight']['quality_score']:.2f}")

    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70 + "\n")

    # Show how to use for future experiments
    print("For real-world use, the agent would:")
    print("1. Run actual SINDyAE training (not simulated)")
    print("2. Analyze full epoch-by-epoch metrics")
    print("3. Store results in contextual memory bank")
    print("4. Make intelligent recommendations based on learned patterns")


if __name__ == "__main__":
    main()
