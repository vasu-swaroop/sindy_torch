"""Hierarchical memory system for experiment retention and forgetting.

Provides intelligent storage and retrieval of NAS experiments with:
- Context-aware bucketing (no cross-dataset contamination)
- Decay-based forgetting to prevent context rot
- Reinforcement through successful reuse
- Pattern-level summarization for learned experience
"""
import os
import time
import json
import hashlib
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict, OrderedDict
from datetime import datetime, timedelta
import numpy as np

@dataclass
class MemoryConfig:
    """Configuration for memory system."""
    # Decay parameters (psychology-inspired forgetting curve)
    decay_rate: float = 0.95  # Daily decay factor
    decay_interval_days: int = 1  # How often to apply decay

    # Active set size limits
    working_memory_capacity: int = 30  # Recent experiments
    max_experiments_per_context: int = 100  # Per-dataset limit

    # Long-term pattern aggregation
    min_patterns_for_summary: int = 3  # Min experiments to form a pattern
    retention_threshold: float = 0.1  # Strength threshold for pruning

    # Reinforcement parameters
    reinforcement_strength: float = 0.25  # How much reuse boosts memory
    auto_consolidate_after_reuse: int = 2  # After N reuses, consolidate


class DecayTracker:
    """Tracks memory strength decay over time."""

    def __init__(self, decay_rate: float = 0.95):
        self.decay_rate = decay_rate
        self.last_decay_time = time.time()

    def calculate_strength(self, last_accessed: float) -> float:
        """Calculate current memory strength based on access history."""
        days_since_access = (time.time() - last_accessed) / 86400

        if days_since_access == 0:
            return 1.0

        # Exponential decay: strength *= rate^days
        decay_factor = self.decay_rate ** days_since_access
        return max(0.0, decay_factor)

    def apply_decay(self, memory_items: Dict[str, Any]) -> List[str]:
        """Apply decay to all items and return those below threshold."""
        pruned = []
        for exp_id, data in memory_items.items():
            strength = self.calculate_strength(data['last_accessed'])
            data['current_strength'] = strength

            if strength < 0.01:  # Very weak memories flagged for cleanup
                pruned.append(exp_id)

        return pruned

    def schedule_decay_check(self, current_time: float) -> bool:
        """Check if it's time to apply scheduled decay."""
        days_since_last = (current_time - self.last_decay_time) / 86400
        should_apply = days_since_last >= 1.0

        if should_apply:
            self.last_decay_time = current_time

        return should_apply


class PatternAggregator:
    """Extracts high-level patterns from clusters of experiments."""

    def __init__(self, min_patterns_for_summary: int = 3):
        self.min_patterns = min_patterns_for_summary

    def extract_feature_profile(self, config: Dict[str, Any]) -> Tuple[str, ...]:
        """Create hashable signature of key config features."""
        profile_parts = []

        # Quantize continuous parameters for pattern grouping
        latent_dim = config.get('latent_dim', 8)
        profile_parts.append(f'latent_bin_{self._bin_value(latent_dim, [4, 8, 12, 16])}')

        poly_order = config.get('poly_order', 2)
        profile_parts.append(f'poly_{poly_order}')

        # Boolean features as explicit flags
        if config.get('include_sine'):
            profile_parts.append('has_sine')
        if config.get('include_exp'):
            profile_parts.append('has_exp')
        if config.get('include_tan'):
            profile_parts.append('has_tan')

        return tuple(sorted(profile_parts))

    def _bin_value(self, value: float, bins: List[float]) -> int:
        """Bin a continuous value into closest discrete level."""
        distances = [abs(value - b) for b in bins]
        return bins[np.argmin(distances)]

    def aggregate_patterns(self, experiments: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Aggregate statistics from a cluster of similar experiments."""
        if len(experiments) < self.min_patterns:
            return None

        # Extract common pattern signature
        signatures = [self.extract_feature_profile(e['config']) for e in experiments]

        # Group by exact pattern match
        signature_counts = defaultdict(list)
        for sig, exp_data in zip(signatures, experiments):
            signature_counts[sig].append(exp_data)

        # Find strongest patterns (most experiments with good results)
        patterns = []
        for sig, exp_list in signature_counts.items():
            if len(exp_list) >= self.min_patterns:
                metrics = {k: [] for k in ['reconstruction_loss', 'sindy_z_loss', 'l1_coefficients']}
                for e in exp_list:
                    for k in metrics.keys():
                        if k in e['metrics']:
                            metrics[k].append(e['metrics'][k])

                patterns.append({
                    'pattern_signature': sig,
                    'count': len(exp_list),
                    'avg_recon_loss': np.mean(metrics['reconstruction_loss']),
                    'std_recon_loss': np.std(metrics['reconstruction_loss']),
                    'avg_sindy_loss': np.mean(metrics['sindy_z_loss']),
                    'avg_l1_norm': np.mean(metrics['l1_coefficients']),
                    'success_rate': sum(1 for m in metrics['reconstruction_loss'] if m < 0.5) / len(metrics['reconstruction_loss'])
                })

        return max(patterns, key=lambda x: x['count'] * x['success_rate'])


class ContextualMemoryBank:
    """Multi-context memory with decay-based forgetting.

    Each experimental context (dataset type, dynamics complexity) has its own
    working memory that decays independently. Successful experiments get reinforced.
    """

    def __init__(self, config: MemoryConfig):
        self.config = config

        # Hierarchical storage:
        # - Working memory: recent experiments for quick access
        # - Long-term memory: pattern abstractions and archived good experiments
        # - All experiments: full history for reference

        self.working_memory = OrderedDict()  # context_name → OrderedDict of exp_ids
        self.long_term_patterns = {}  # pattern_signature → aggregated statistics
        self.all_experiments = {}  # exp_id → full experiment data (never deleted)

        # Decay tracking
        self.decay_tracker = DecayTracker(config.decay_rate)
        self.consolidation_counter = defaultdict(int)  # exp_id → reuse count

        # Pattern aggregator
        self.pattern_agg = PatternAggregator(config.min_patterns_for_summary)

        # Initialize default context (for unclassified experiments)
        self._ensure_context('_default_')

    def _ensure_context(self, context_name: str):
        """Ensure working memory bucket exists for this context."""
        if context_name not in self.working_memory:
            self.working_memory[context_name] = OrderedDict()

    def record_experiment(
        self,
        exp_id: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        pattern_signatures: List[str],
        context_name: str = '_default_'
    ):
        """Record a new experiment into memory."""

        # Initialize context if needed
        self._ensure_context(context_name)

        # Create memory entry
        exp_entry = {
            'exp_id': exp_id,
            'config': config.copy(),
            'metrics': metrics.copy(),
            'pattern_signatures': pattern_signatures,
            'context': context_name,
            'timestamp': time.time(),
            'last_accessed': time.time(),
            'usage_count': 0,
            'strength': 1.0,
            'status': 'new'
        }

        # Store in working memory (LRU order)
        self.working_memory[context_name][exp_id] = exp_entry

        # Store full history
        self.all_experiments[exp_id] = exp_entry

        # Check if we need to prune this context
        if len(self.working_memory[context_name]) > self.config.max_experiments_per_context:
            self._prune_low_strength(context_name)

    def access_experiment(self, exp_id: str):
        """Mark experiment as accessed - updates LRU order and refreshes strength."""
        # Find which context this experiment belongs to
        for context_name, experiments in self.working_memory.items():
            if exp_id in experiments:
                exp = experiments[exp_id]

                # Move to end (most recently accessed)
                self.working_memory[context_name].move_to_end(exp_id)

                # Update access time
                exp['last_accessed'] = time.time()

                # Calculate current strength
                decay_factor = self.decay_tracker.calculate_strength(exp['timestamp'])
                exp['strength'] = max(1.0, decay_factor + 0.5 * exp['usage_count'])
                break

    def reuse_experiment(self, exp_id: str) -> bool:
        """Mark experiment as successfully reused - reinforces memory."""
        # Find experiment
        for context_name, experiments in self.working_memory.items():
            if exp_id in experiments:
                exp = experiments[exp_id]

                # Boost usage count and strength
                exp['usage_count'] += 1

                # Apply reinforcement
                exp['strength'] = min(1.0,
                    self.decay_tracker.calculate_strength(exp['timestamp']) +
                    self.config.reinforcement_strength * exp['usage_count']
                )

                # Track for consolidation
                self.consolidation_counter[exp_id] += 1

                # Auto-consolidate to long-term if sufficiently proven
                if self.consolidation_counter[exp_id] >= self.config.auto_consolidate_after_reuse:
                    self._consolidate_to_long_term(exp_id, context_name)
                    self.consolidation_counter[exp_id] = 0

                return True

        return False

    def _consolidate_to_long_term(self, exp_id: str, context_name: str):
        """Move experiment's value to pattern-level aggregation."""
        exp = self.working_memory[context_name][exp_id]

        # Add signature to known patterns
        for sig in exp['pattern_signatures']:
            if sig not in self.long_term_patterns:
                self.long_term_patterns[sig] = []
            self.long_term_patterns[sig].append(exp)

    def recall(
        self,
        context_name: str = '_default_',
        required_patterns: Optional[List[str]] = None,
        n_best: int = 10
    ) -> List[Dict[str, Any]]:
        """Recall relevant experiments for current query.

        Args:
            context_name: Which experimental context to search
            required_patterns: Filter to experiments with these pattern signatures
            n_best: Number of top results

        Returns:
            List of experiment entries sorted by strength and relevance
        """
        if context_name not in self.working_memory:
            return []

        experiments = list(self.working_memory[context_name].items())

        # Score each experiment
        scored = []
        for exp_id, exp_data in experiments:
            score = 0.0

            # Base strength score
            score += exp_data['strength'] * 2.0

            # Usage bonus (successfully reused experiments)
            score += exp_data['usage_count'] * 1.5

            # Pattern match bonus
            if required_patterns:
                matches = sum(1 for p in exp_data['pattern_signatures']
                            if any(rp in p for rp in required_patterns))
                score += matches * 0.5

            scored.append((exp_id, exp_data, score))

        # Sort by score (descending) and return top-N
        scored.sort(key=lambda x: x[2], reverse=True)

        return [dict(exp_data, score=score) for exp_id, exp_data, score in scored[:n_best]]

    def get_pattern_summary(self, context_name: str = None) -> List[Dict[str, Any]]:
        """Get aggregated pattern statistics from long-term memory."""
        summaries = []

        for sig, experiments in self.long_term_patterns.items():
            # Filter by context if specified
            if context_name:
                experiments = [e for e in experiments
                             if e.get('context') == context_name]

            if len(experiments) >= self.config.min_patterns_for_summary:
                metrics_agg = {}
                for metric in ['reconstruction_loss', 'sindy_z_loss', 'l1_coefficients']:
                    values = [e['metrics'].get(metric, float('inf'))
                            for e in experiments]
                    metrics_agg[metric] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': min(values),
                        'max': max(values)
                    }

                # Extract typical config from this pattern
                latent_dims = [e['config'].get('latent_dim', 8) for e in experiments]
                poly_orders = [e['config'].get('poly_order', 2) for e in experiments]

                summaries.append({
                    'pattern_signature': sig,
                    'experiment_count': len(experiments),
                    'success_rate': sum(1 for v in metrics_agg['reconstruction_loss']['mean']
                                       if v < 0.5) / len(metrics_agg['reconstruction_loss']['mean']),
                    'metrics_summary': metrics_agg,
                    'typical_config': {
                        'latent_dim': int(np.median(latent_dims)),
                        'poly_order': int(np.median(poly_orders))
                    },
                    'representative_experiments': [e['exp_id'] for e in experiments[:3]]
                })

        return sorted(summaries, key=lambda x: x['experiment_count'], reverse=True)

    def decay_check(self) -> List[str]:
        """Apply scheduled decay and return pruned experiment IDs."""
        all_pruned = []

        for context_name in list(self.working_memory.keys()):
            # Apply decay to all items in this context
            for exp_id, exp_data in self.working_memory[context_name].items():
                strength = self.decay_tracker.calculate_strength(exp_data['last_accessed'])
                exp_data['current_strength'] = strength

                if strength < self.config.retention_threshold:
                    all_pruned.append(exp_id)

        # Prune weak experiments (keep for archival, not deletion from all_experiments)
        for context_name in list(self.working_memory.keys()):
            to_prune = [eid for eid, data in self.working_memory[context_name].items()
                       if data.get('current_strength', 1.0) < self.config.retention_threshold]

            for exp_id in to_prune:
                del self.working_memory[context_name][exp_id]

        return all_pruned

    def prune_inactive(self, context_name: str = '_default_', min_age_hours: int = 24):
        """Remove experiments that haven't been accessed recently."""
        if context_name not in self.working_memory:
            return []

        current_time = time.time()
        threshold = current_time - (min_age_hours * 3600)

        pruned = []
        for exp_id, exp_data in list(self.working_memory[context_name].items()):
            if exp_data['last_accessed'] < threshold:
                del self.working_memory[context_name][exp_id]
                pruned.append(exp_id)

        return pruned

    def get_recommended_next_config(
        self,
        context_name: str = '_default_',
        current_hypothesis: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Based on successful patterns, suggest modifications to a hypothesis.

        Args:
            context_name: Context to search for recommendations
            current_hypothesis: Current config being considered

        Returns:
            Dictionary with suggested config and reasoning
        """
        if not self.long_term_patterns:
            # No learned patterns yet - return original hypothesis
            return {
                'config': current_hypothesis or {},
                'reasoning': 'No historical data for recommendations',
                'confidence': 0.0
            }

        best_pattern = None
        best_success_rate = 0.0

        # Find best-matching pattern in context
        for sig, experiments in self.long_term_patterns.items():
            if context_name and not all(e.get('context') == context_name for e in experiments):
                continue

            success_rate = sum(1 for e in experiments
                             if e['metrics'].get('reconstruction_loss', float('inf')) < 0.5) / len(experiments)

            if success_rate > best_success_rate:
                best_success_rate = success_rate
                best_pattern = sig

        if best_pattern is None:
            return {
                'config': current_hypothesis or {},
                'reasoning': 'No strong patterns found in context',
                'confidence': 0.0
            }

        # Extract pattern-based recommendations
        recommendations = []
        for sig in best_pattern:
            if sig.startswith('latent_bin'):
                val = int(sig.replace('latent_bin_', ''))
                if current_hypothesis and current_hypothesis.get('latent_dim') != val:
                    recommendations.append({
                        'param': 'latent_dim',
                        'suggested': val,
                        'reason': f'Pattern {sig} shows best results for this context'
                    })
            elif sig.startswith('poly_'):
                val = int(sig.replace('poly_', ''))
                if current_hypothesis and current_hypothesis.get('poly_order') != val:
                    recommendations.append({
                        'param': 'poly_order',
                        'suggested': val,
                        'reason': f'Pattern {sig} shows best results for this context'
                    })

        return {
            'config': current_hypothesis or {},
            'recommendations': recommendations,
            'reasoning': f'Based on pattern with {best_success_rate:.1%} success rate',
            'confidence': best_success_rate
        }


# Convenience factory function
def create_memory_bank(config: Optional[MemoryConfig] = None) -> ContextualMemoryBank:
    """Create a memory bank with default or custom configuration."""
    if config is None:
        config = MemoryConfig()
    return ContextualMemoryBank(config)
