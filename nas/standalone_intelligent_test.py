#!/usr/bin/env python3
"""Standalone test of intelligent NAS agent - no package dependencies."""
import sys
import os
import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from collections import OrderedDict
from enum import Enum

# Add current directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory_bank import MemoryConfig, create_memory_bank


def test_memory_bank():
    """Test the memory bank's forgetting and recall behavior."""

    print("\n" + "=" * 70)
    print("TESTING MEMORY BANK - Contextual Storage & Decay Forgetting")
    print("=" * 70)

    config = MemoryConfig(
        decay_rate=0.9,
        working_memory_capacity=50,
        retention_threshold=0.1
    )

    memory = create_memory_bank(config)

    # Simulate recording experiments over time
    print("\n--- Recording Experiments ---")

    # Record some promising experiments
    for i in range(5):
        config_i = {
            'latent_dim': 4,
            'poly_order': 2,
            'include_sine': True
        }
        memory.record_experiment(
            exp_id=f"exp_{i}",
            config=config_i,
            metrics={'reconstruction_loss': 0.3 + i * 0.05},
            pattern_signatures=['latent_small', 'poly_2', 'sine_terms'],
            context_name='pendulum'
        )
        print(f"Recorded exp_{i}: {config_i} -> recon_loss={0.3 + i * 0.05:.3f}")

    # Record some failed experiments
    for i in range(5, 10):
        config_i = {
            'latent_dim': 16,
            'poly_order': 3,
            'include_sine': False
        }
        memory.record_experiment(
            exp_id=f"exp_{i}",
            config=config_i,
            metrics={'reconstruction_loss': 1.0 + (i - 5) * 0.1},
            pattern_signatures=['latent_large', 'poly_3'],
            context_name='pendulum'
        )
        print(f"Recorded exp_{i}: {config_i} -> recon_loss={1.0 + (i - 5) * 0.1:.3f}")

    # Simulate access pattern (reuse some experiments)
    print("\n--- Accessing Experiments ---")
    memory.access_experiment("exp_0")  # Successfully used
    memory.reuse_experiment("exp_0")   # Confirmed good
    memory.access_experiment("exp_3")  # Used
    time.sleep(0.1)  # Small delay to simulate passage

    print("\n--- Testing Recall ---")
    results = memory.recall(context_name='pendulum', n_best=5)

    print("\nTop recalled experiments (sorted by strength + relevance):")
    for r in results:
        print(f"  exp_{r['exp_id'][4:]}: strength={r['strength']:.2f}, "
              f"recon_loss={r['metrics']['reconstruction_loss']:.3f}, "
              f"usage_count={r['usage_count']}")

    # Check decay
    print("\n--- Testing Decay ---")
    pruned = memory.decay_check()
    print(f"After decay check, {len(pruned)} experiments flagged for potential pruning")

    print("\n" + "=" * 70)


def test_training_analyzer():
    """Test training curve pattern analysis."""

    print("\n" + "=" * 70)
    print("TESTING TRAINING CURVE ANALYZER - Pattern Detection")
    print("=" * 70)

    from training_analyzer import TrainingCurveAnalyzer, TrainingIssue

    analyzer = TrainingCurveAnalyzer()

    # Test Case 1: Fast convergence (good training dynamics)
    print("\n--- Case 1: Fast Convergence ---")
    fast_metrics = [
        {'reconstruction_loss': 1.0 * (0.8 ** i), 'sindy_z_loss': 0.5 * (0.9 ** i)}
        for i in range(30)
    ]

    insight = analyzer.analyze(fast_metrics, {'latent_dim': 4})
    print(f"Convergence: {insight.convergence_speed}")
    print(f"Final state: {insight.final_state}")
    print(f"Quality score: {insight.quality_score:.2f}")
    print(f"Issues detected: {[i.value for i in insight.detected_issues]}")

    # Test Case 2: Slow convergence with tradeoff (problematic)
    print("\n--- Case 2: Tradeoff Conflict ---")

    def generate_conflict_metrics():
        metrics = []
        for i in range(40):
            recon = 1.0 / (1 + 0.02 * i) if i < 20 else 0.85 + 0.01 * (i - 20)
            sindy = 0.1 + 0.01 * i
            metrics.append({'reconstruction_loss': recon, 'sindy_z_loss': sindy})
        return metrics

    conflict_metrics = generate_conflict_metrics()
    insight = analyzer.analyze(conflict_metrics, {'latent_dim': 8})

    print(f"Convergence: {insight.convergence_speed}")
    print(f"Final state: {insight.final_state}")
    print(f"Quality score: {insight.quality_score:.2f}")
    issues = [i.value for i in insight.detected_issues]
    print(f"Issues detected: {issues}")

    # Test Case 3: Early plateau (underfitting)
    print("\n--- Case 3: Early Plateau ---")

    def generate_plateau_metrics():
        metrics = []
        for i in range(30):
            recon = 0.8 + 0.05 * (1 if i > 5 else 0)  # Plateaus at epoch 5
            sindy = 0.2
            metrics.append({'reconstruction_loss': recon, 'sindy_z_loss': sindy})
        return metrics

    plateau_metrics = generate_plateau_metrics()
    insight = analyzer.analyze(plateau_metrics, {'latent_dim': 16})

    print(f"Convergence: {insight.convergence_speed}")
    print(f"Final state: {insight.final_state}")
    print(f"Quality score: {insight.quality_score:.2f}")
    issues = [i.value for i in insight.detected_issues]
    print(f"Issues detected: {issues}")

    # Show recommendations
    print("\n--- Recommendations from Analysis ---")
    recommendations = analyzer.get_recommendations(insight)
    for rec in recommendations[:3]:
        print(f"  [{rec['priority'].upper()}] Issue: {rec['issue']}")
        print(f"         Action: {rec['action']}")

    print("\n" + "=" * 70)


def test_intelligent_agent_workflow():
    """Test full intelligent NAS agent workflow."""

    print("\n" + "=" * 70)
    print("TESTING INTELLIGENT NAS AGENT - Full Workflow")
    print("=" * 70)

    # Import here to avoid package issues
    from training_analyzer import TrainingCurveAnalyzer

    # Simple in-memory agent simulation (no complex imports)
    memory_config = MemoryConfig(
        decay_rate=0.95,
        working_memory_capacity=30
    )
    memory_bank = create_memory_bank(memory_config)
    analyzer = TrainingCurveAnalyzer()

    print("\n--- Simulating 10 NAS Trials ---\n")

    trial_history = []

    for trial in range(10):
        # Random hypothesis
        import random
        hypothesis = {
            'latent_dim': random.choice([4, 8, 16]),
            'poly_order': random.choice([1, 2]),
            'include_sine': random.choice([True, False])
        }

        # Simulate training based on config (simpler configs = better results)
        if hypothesis['latent_dim'] <= 8 and hypothesis['poly_order'] >= 2:
            base_loss = 0.3 + random.uniform(-0.1, 0.2)
        else:
            base_loss = 0.7 + random.uniform(-0.1, 0.3)

        epoch_metrics = [
            {'reconstruction_loss': base_loss * (0.9 ** i), 'sindy_z_loss': 0.05}
            for i in range(20)
        ]
        final_metrics = {'reconstruction_loss': epoch_metrics[-1]['reconstruction_loss']}

        # Analyze training dynamics
        insight = analyzer.analyze(epoch_metrics, hypothesis)

        print(f"Trial {trial + 1}: latent_dim={hypothesis['latent_dim']}, "
              f"poly_order={hypothesis['poly_order']}")
        print(f"  Result: recon_loss={final_metrics['reconstruction_loss']:.4f}")
        print(f"  Analysis: convergence={insight.convergence_speed}, "
              f"quality={insight.quality_score:.2f}")

        # Record in memory
        pattern_signatures = [
            f'latent_{hypothesis["latent_dim"]}',
            f'poly_{hypothesis["poly_order"]}'
        ]
        if hypothesis['include_sine']:
            pattern_signatures.append('sine_terms')

        memory_bank.record_experiment(
            exp_id=f"trial_{trial}",
            config=hypothesis,
            metrics=final_metrics,
            pattern_signatures=pattern_signatures,
            context_name='pendulum'
        )

        trial_history.append({
            'trial': trial,
            'config': hypothesis,
            'metrics': final_metrics,
            'quality': insight.quality_score
        })

    # After learning from some trials, get recommendations
    print("\n--- Agent Recommendation (after learning) ---")
    if len(trial_history) >= 5:
        # Find best past config
        best_trial = min(trial_history, key=lambda x: x['metrics']['reconstruction_loss'])

        rec = memory_bank.get_recommended_next_config(
            context_name='pendulum',
            current_hypothesis={'latent_dim': 8, 'poly_order': 1}  # Starting from suboptimal
        )

        print(f"Starting hypothesis: latent_dim=8, poly_order=1")
        print(f"\nAgent recommendation based on learned experience:")
        print(f"  Reasoning: {rec['reasoning']}")
        print(f"  Confidence: {rec['confidence']:.2f}")

        for mod in rec.get('recommendations', []):
            print(f"\n  Suggested modification:")
            print(f"    {mod['parameter']}: {mod['current']} -> {mod['suggested']}")
            print(f"    Reason: {mod['reason']}")

    print("\n" + "=" * 70)


def main():
    """Run all tests."""

    print("\n" + "█" * 70)
    print("INTELLIGENT NAS - LEARNED EXPERIENCE SYSTEM")
    print("Demonstrating: Contextual Memory + Training Analysis + Recommendations")
    print("█" * 70)

    # Run individual tests
    test_memory_bank()
    test_training_analyzer()
    test_intelligent_agent_workflow()

    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70 + "\n")

    print("Summary of what the intelligent system provides:")
    print("1. Context-aware memory: Experiments stored by dataset/context type")
    print("2. Decay-based forgetting: Low-strength experiments fade over time")
    print("3. Training analysis: Detects convergence issues, conflicts, plateaus")
    print("4. Pattern learning: Identifies which config combinations work best")
    print("5. Recommendations: Suggests modifications based on past experience")


if __name__ == "__main__":
    main()
