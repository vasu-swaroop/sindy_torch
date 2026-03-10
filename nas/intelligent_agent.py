"""Intelligent NAS agent with learned experience and training interpretation.

Combines:
- Training curve pattern analysis
- Contextual memory with decay-based forgetting
- Learned recommendations for next experiments
- Active hypothesis refinement based on detected issues
"""
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

import numpy as np

from .memory_bank import ContextualMemoryBank, MemoryConfig, create_memory_bank
from .training_analyzer import TrainingCurveAnalyzer, TrainingInsight, TrainingIssue


@dataclass
class IntelligentSearchConfig:
    """Configuration for intelligent NAS agent."""

    # Context parameters (decay-based forgetting)
    decay_rate: float = 0.95
    working_memory_capacity: int = 30
    retention_threshold: float = 0.1

    # Active learning
    min_experiments_for_recommendations: int = 10
    reuse_reinforcement_strength: float = 0.25

    # Analysis thresholds
    min_epoch_metrics: int = 20  # Need this many epochs before analyzing

    # Output
    output_dir: str = "nas_intelligent_results"


@dataclass
class SearchSuggestion:
    """Suggested next experiment with reasoning."""
    config: Dict[str, Any]
    reasoning: str
    confidence: float  # 0.0 to 1.0
    recommended_modifications: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'config': self.config,
            'reasoning': self.reasoning,
            'confidence': self.confidence,
            'recommendations': self.recommended_modifications
        }


class IntelligentNASAgent:
    """NAS agent with learned experience and training interpretation.

    This agent goes beyond simple hyperparameter search by:
    1. Analyzing training dynamics to understand WHY a config works/fails
    2. Learning which hyperparameters lead to which training patterns
    3. Making recommendations based on detected issues
    4. Forgetting irrelevant experiments over time (prevents context rot)

    Example usage:
        agent = IntelligentNASAgent(config=intelligent_config)

        for trial in range(50):
            # Get intelligent suggestion
            suggestion = agent.suggest_next_experiment(trial, current_hypothesis)
            print(f"Trial {trial}: {suggestion.reasoning}")

            # Run training and record metrics
            results = train_sindy_ae(suggestion.config)

            # Agent learns from analysis
            agent.record_experiment(
                config=suggestion.config,
                epoch_metrics=results.epoch_metrics,
                final_metrics=results.final_metrics
            )

            # Get interpretability of this trial
            insights = agent.get_trial_insights(trial)
            print(f"Detected: {insights.detected_issues}")
    """

    def __init__(self, config: IntelligentSearchConfig):
        self.config = config

        # Memory bank for storing and retrieving experiments
        memory_config = MemoryConfig(
            decay_rate=config.decay_rate,
            working_memory_capacity=config.working_memory_capacity,
            retention_threshold=config.retention_threshold
        )
        self.memory_bank = create_memory_bank(memory_config)

        # Training curve analyzer
        self.analyzer = TrainingCurveAnalyzer()

        # History of all trials (for reference)
        self.all_trials: List[Dict[str, Any]] = []

        # Track which experiments have been successfully reused
        self.reused_experiments = set()

    def suggest_next_experiment(
        self,
        trial_number: int,
        current_hypothesis: Optional[Dict[str, Any]] = None,
        context_name: str = '_default_'
    ) -> SearchSuggestion:
        """Suggest next experiment based on learned experience.

        Args:
            trial_number: Current trial index
            current_hypothesis: Base configuration being considered
            context_name: Experimental context (e.g., dataset type)

        Returns:
            Suggested configuration with reasoning
        """
        # Need minimum experiments before making recommendations
        if len(self.all_trials) < self.config.min_experiments_for_recommendations:
            return SearchSuggestion(
                config=current_hypothesis or {},
                reasoning=f"Only {len(self.all_trials)} trials so far - exploring broadly",
                confidence=0.0
            )

        # Get recommendations from memory bank
        rec = self.memory_bank.get_recommended_next_config(
            context_name=context_name,
            current_hypothesis=current_hypothesis
        )

        modifications = []

        for recommendation in rec['recommendations']:
            param = recommendation['param']
            suggested_value = recommendation['suggested']

            # Only add if current hypothesis differs
            if current_hypothesis and current_hypothesis.get(param) != suggested_value:
                modifications.append({
                    'parameter': param,
                    'current': current_hypothesis.get(param),
                    'suggested': suggested_value,
                    'reason': recommendation['reason']
                })

        return SearchSuggestion(
            config=current_hypothesis or rec['config'],
            reasoning=rec['reasoning'],
            confidence=rec['confidence'],
            recommended_modifications=modifications
        )

    def record_experiment(
        self,
        exp_id: str,
        config: Dict[str, Any],
        epoch_metrics: List[Dict[str, float]],
        final_metrics: Dict[str, float],
        context_name: str = '_default_'
    ):
        """Record experiment and analyze for learning."""

        # Analyze training dynamics
        insight = self.analyzer.analyze(epoch_metrics, config)

        # Create pattern signatures from config
        pattern_signatures = self._create_pattern_signatures(config)

        # Record in memory bank
        self.memory_bank.record_experiment(
            exp_id=exp_id,
            config=config,
            metrics=final_metrics,
            pattern_signatures=pattern_signatures,
            context_name=context_name
        )

        # Store full trial record
        trial_record = {
            'trial_id': exp_id,
            'config': config,
            'epoch_metrics': epoch_metrics,
            'final_metrics': final_metrics,
            'insight': insight.to_dict(),
            'patterns': pattern_signatures,
            'timestamp': time.time()
        }

        self.all_trials.append(trial_record)

    def get_trial_insights(self, trial_number: int) -> Optional[TrainingInsight]:
        """Get analysis insights for a specific trial."""
        if trial_number >= len(self.all_trials):
            return None

        trial = self.all_trials[trial_number]
        return TrainingInsight(
            convergence_speed=trial['insight']['convergence_speed'],
            final_state=trial['insight']['final_state'],
            detected_issues=[],  # Would need to parse from string list
            patterns=[],  # Similar issue
            quality_score=trial['insight']['quality_score']
        )

    def reuse_successful_experiment(
        self,
        exp_id: str,
        new_config: Optional[Dict[str, Any]] = None
    ):
        """Mark an experiment as successfully reused.

        This reinforces the memory of this experiment and helps it stay
        in the active working memory for future recommendations.

        Args:
            exp_id: ID of experiment being reused
            new_config: Modified config if experiment was adapted
        """
        # Reinforce memory strength
        self.memory_bank.reuse_experiment(exp_id)
        self.reused_experiments.add(exp_id)

    def apply_insight_based_modifications(
        self,
        base_config: Dict[str, Any],
        insight: TrainingInsight
    ) -> Dict[str, Any]:
        """Modify a configuration based on training insights.

        This applies learned strategies to fix common issues:
        - Slow convergence → reduce latent_dim or increase lr
        - Tradeoff conflict → adjust sindy weight
        - Early plateau → expand network width

        Args:
            base_config: Original configuration
            insight: Training insight with detected issues

        Returns:
            Modified configuration
        """
        modified = base_config.copy()

        if TrainingIssue.SLOW_CONVERGENCE in insight.detected_issues:
            # Reduce latent dim for faster convergence
            current_latent = modified.get('latent_dim', 8)
            if current_latent > 4:
                modified['latent_dim'] = max(4, current_latent - 4)

        if TrainingIssue.TRADEOFF_CONFLICT in insight.detected_issues:
            # Suggest adjusting sindy regularization strength
            # This is returned as a recommendation rather than auto-applied
            pass  # Manual tuning suggested

        if TrainingIssue.EARLY_PLATEAU in insight.detected_issues:
            # Expand network capacity
            current_width = modified.get('ae_widths_0', 64)
            modified['ae_widths_0'] = current_width * 2

        return modified

    def get_context_summary(self, context_name: str = '_default_') -> Dict[str, Any]:
        """Get summary of learned experience in a specific context."""
        pattern_summaries = self.memory_bank.get_pattern_summary(context_name)

        # Aggregate statistics across all trials
        total_trials = sum(1 for t in self.all_trials if t.get('context') == context_name)
        successful_trials = sum(
            1 for t in self.all_trials
            if t.get('context') == context_name and t['final_metrics'].get('reconstruction_loss', 1.0) < 0.5
        )

        # Detection rate of issues (learned failure modes)
        issue_counts = {}
        for trial in self.all_trials:
            if trial.get('context') == context_name:
                for issue in trial['insight']['detected_issues']:
                    issue_counts[issue] = issue_counts.get(issue, 0) + 1

        return {
            'context': context_name,
            'total_trials': total_trials,
            'successful_trials': successful_trials,
            'success_rate': successful_trials / max(1, total_trials),
            'learned_patterns': pattern_summaries[:5],  # Top 5 patterns
            'common_issues': issue_counts,
            'memory_strength': sum(
                e.get('strength', 0) for c in self.memory_bank.working_memory.values()
                for e in list(c.values())
            ) / max(1, total_trials)
        }

    def decay_check(self):
        """Apply scheduled decay and prune forgotten experiments."""
        pruned = self.memory_bank.decay_check()

        if pruned:
            print(f"Pruned {len(pruned)} low-strength experiments from memory")

    def get_learning_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of what the agent has learned."""
        summaries = []

        # Get patterns from each context
        for context_name in self.memory_bank.working_memory.keys():
            summaries.append(self.get_context_summary(context_name))

        # Overall learning statistics
        return {
            'total_experiments_tried': len(self.all_trials),
            'experiments_reused': len(self.reused_experiments),
            'contexts_explored': len(summaries),
            'context_summaries': summaries,
            'best_overall_trial': self._get_best_trial() if self.all_trials else None
        }

    def _create_pattern_signatures(self, config: Dict[str, Any]) -> List[str]:
        """Create hashable signature of config features."""
        signatures = []

        # Latent dim binning
        latent_dim = config.get('latent_dim', 8)
        if latent_dim <= 4:
            signatures.append('latent_tiny')
        elif latent_dim <= 8:
            signatures.append('latent_small')
        else:
            signatures.append('latent_large')

        # Polynomial order
        poly_order = config.get('poly_order', 2)
        signatures.append(f'poly_{poly_order}')

        # Boolean feature flags
        if config.get('include_sine'):
            signatures.append('sine_terms')
        if config.get('include_exp'):
            signatures.append('exp_terms')
        if config.get('include_tan'):
            signatures.append('tan_terms')

        return signatures

    def _get_best_trial(self) -> Dict[str, Any]:
        """Get the best trial based on reconstruction loss."""
        if not self.all_trials:
            return None

        best = min(
            self.all_trials,
            key=lambda t: t['final_metrics'].get('reconstruction_loss', float('inf'))
        )

        return {
            'trial_id': best['trial_id'],
            'config': best['config'],
            'reconstruction_loss': best['final_metrics'].get('reconstruction_loss'),
            'quality_score': best['insight']['quality_score']
        }


# Example usage when run as script
if __name__ == "__main__":
    import random

    # Create intelligent agent
    config = IntelligentSearchConfig(
        output_dir="nas_intelligent_results",
        min_experiments_for_recommendations=5
    )

    agent = IntelligentNASAgent(config)

    print("\n=== Simulating NAS with learned experience ===\n")

    # Simulate trials with different configs
    for trial in range(15):
        # Get suggestion
        hypothesis = {
            'latent_dim': random.choice([4, 8, 16]),
            'poly_order': random.choice([1, 2]),
            'include_sine': random.choice([True, False])
        }

        suggestion = agent.suggest_next_experiment(trial, hypothesis)

        print(f"\nTrial {trial}:")
        print(f"  Hypothesis: latent_dim={hypothesis['latent_dim']}, poly_order={hypothesis['poly_order']}")
        print(f"  Recommendation: {suggestion.reasoning} (confidence: {suggestion.confidence:.2f})")

        # Simulate training results
        recon_loss = random.uniform(0.1, 2.0) * (1.0 - suggestion.confidence * 0.5)
        sindy_loss = random.uniform(0.01, 0.1)

        epoch_metrics = [
            {'reconstruction_loss': recon_loss * np.exp(-0.05 * i), 'sindy_z_loss': sindy_loss}
            for i in range(30)
        ]

        final_metrics = {
            'reconstruction_loss': recon_loss,
            'sindy_z_loss': sindy_loss
        }

        # Record experiment (agent learns from this)
        agent.record_experiment(
            exp_id=f"trial_{trial}",
            config=hypothesis,
            epoch_metrics=epoch_metrics,
            final_metrics=final_metrics
        )

    print("\n=== Learning Summary ===")
    summary = agent.get_learning_summary()
    print(f"Total trials: {summary['total_experiments_tried']}")
    print(f"Best trial reconstruction loss: {summary['best_overall_trial']['reconstruction_loss']:.4f}")
    print(f"Patterns learned: {len(summary['context_summaries'][0]['learned_patterns']) if summary['context_summaries'] else 0}")
