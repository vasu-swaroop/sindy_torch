"""Training curve analysis for NAS experiment interpretation.

Analyzes epoch-level training metrics to extract meaningful patterns:
- Convergence speed and stability
- Dynamics-reconstruction tradeoffs
- Early warning signs of failure modes
- Recommendations based on observed dynamics
"""
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum


class TrainingPhase(Enum):
    """Phases detected in training curves."""
    INITIAL_RAPID_DROPOFF = "initial_rapid_dropoff"  # First few epochs
    SLOW_CONVERGENCE = "slow_convergence"
    PLATEAU = "plateau"
    OSCILLATION = "oscillation"
    DIVERGENCE = "divergence"


class TrainingIssue(Enum):
    """Common training issues detected from curves."""
    TRADEOFF_CONFLICT = "dynamics_reconstruction_conflict"  # One goes up, other down
    EARLY_PLATEAU = "early_plateau"  # Underfitting
    LATE_SPIKE = "late_spike"  # Sudden metric degradation
    UNSTABLE_SINDY = "unstable_sindy_coefficients"
    SLOW_CONVERGENCE = "slow_convergence"


@dataclass
class TrainingPattern:
    """Represents a detected training pattern."""
    pattern_type: str
    severity: float  # 0.0 (minor) to 1.0 (critical)
    epoch_start: int
    description: str
    recommended_action: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            'pattern_type': self.pattern_type,
            'severity': self.severity,
            'epoch_start': self.epoch_start,
            'description': self.description,
            'recommended_action': self.recommended_action
        }


@dataclass
class TrainingInsight:
    """High-level interpretation of training dynamics."""
    convergence_speed: str  # fast, moderate, slow
    final_state: str  # converged, plateauing, diverging
    detected_issues: List[TrainingIssue]
    patterns: List[TrainingPattern]
    quality_score: float  # Overall health (0-1)

    def to_dict(self) -> dict:
        return {
            'convergence_speed': self.convergence_speed,
            'final_state': self.final_state,
            'detected_issues': [i.value for i in self.detected_issues],
            'patterns': [p.to_dict() for p in self.patterns],
            'quality_score': self.quality_score
        }


class TrendDetector:
    """Detect trends in metric sequences."""

    @staticmethod
    def is_increasing(values: np.ndarray, threshold: float = 0.01) -> bool:
        """Check if values show increasing trend."""
        if len(values) < 3:
            return False

        # Linear regression slope
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]

        # Normalized slope (relative to mean)
        mean_val = np.mean(values)
        if abs(mean_val) < 1e-6:
            return False

        normalized_slope = slope / mean_val
        return normalized_slope > threshold

    @staticmethod
    def is_decreasing(values: np.ndarray, threshold: float = -0.01) -> bool:
        """Check if values show decreasing trend."""
        return TrendDetector.is_increasing(-values, -threshold)

    @staticmethod
    def is_oscillating(values: np.ndarray, window: int = 5) -> bool:
        """Check for oscillatory behavior."""
        if len(values) < window * 2:
            return False

        # Count direction changes
        diffs = np.diff(values)
        sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)

        # If many direction changes, it's oscillating
        change_ratio = sign_changes / (len(diffs) - 1)
        return change_ratio > 0.3

    @staticmethod
    def detect_plateau(values: np.ndarray, threshold: float = 0.001, window: int = 5) -> Tuple[bool, int]:
        """Detect if curve has plateaued. Returns (is_plateau, start_epoch)."""
        if len(values) < window * 2:
            return False, -1

        # Moving average slope
        for i in range(window, len(values) - window):
            window_values = values[i:i+window]
            slope = np.polyfit(np.arange(len(window_values)), window_values, 1)[0]

            # Small slope relative to mean = plateau
            if abs(slope) < threshold * np.abs(np.mean(values)) or len(values) < 1e-6:
                return True, i - window

        return False, -1


class TrainingCurveAnalyzer:
    """Analyzes training dynamics from epoch-level metrics.

    Detects patterns like:
    - Convergence speed (fast/slow)
    - Tradeoff conflicts (recon improving, sindy degrading)
    - Plateaus and early stopping candidates
    - Divergence warnings
    """

    def __init__(self):
        self.recommended_actions = {
            'tradeoff_conflict': 'Consider earlier regularization or lower sindy weight',
            'early_plateau': 'Try larger model capacity or more training epochs',
            'late_spike': 'Learning rate may be too high; consider decay schedule',
            'unstable_sindy': 'Increase SINDy regularization strength',
            'slow_convergence': 'Try smaller latent_dim or higher learning rate'
        }

    def analyze(
        self,
        epoch_metrics: List[Dict[str, float]],
        config: Optional[Dict[str, Any]] = None
    ) -> TrainingInsight:
        """Analyze training dynamics and return insights."""

        if len(epoch_metrics) < 10:
            return TrainingInsight(
                convergence_speed="unknown",
                final_state="insufficient_data",
                detected_issues=[],
                patterns=[],
                quality_score=0.0
            )

        # Extract metric series
        recon_losses = np.array([m['reconstruction_loss'] for m in epoch_metrics])
        sindy_z_losses = np.array([m.get('sindy_z_loss', m['reconstruction_loss']) for m in epoch_metrics])
        l1_norms = np.array([m.get('l1_coefficients', 0) for m in epoch_metrics])

        # Detect convergence speed
        early_recon = recon_losses[:min(5, len(recon_losses))]
        late_recon = recon_losses[max(5, len(recon_losses)//2):]

        if np.mean(late_recon) < 0.1 * np.mean(early_recon):
            convergence_speed = "fast"
        elif np.mean(late_recon) < 0.5 * np.mean(early_recon):
            convergence_speed = "moderate"
        else:
            convergence_speed = "slow"

        # Detect final state
        is_plateau, plateau_start = TrendDetector.detect_plateau(recon_losses, threshold=1e-4)
        is_diverging = TrendDetector.is_increasing(recon_losses[-10:], threshold=0.01)

        if is_diverging:
            final_state = "diverging"
        elif is_plateau and plateau_start < len(recon_losses) * 0.7:
            final_state = "plateaued_early"
        elif is_plateau:
            final_state = "converged"
        else:
            final_state = "still_converging"

        # Detect issues
        issues = self._detect_issues(recon_losses, sindy_z_losses, l1_norms)

        # Detect patterns
        patterns = self._detect_patterns(epoch_metrics, recon_losses, sindy_z_losses, l1_norms, issues)

        # Compute quality score (0-1, higher is better)
        quality_score = self._compute_quality_score(convergence_speed, final_state, issues, patterns)

        return TrainingInsight(
            convergence_speed=convergence_speed,
            final_state=final_state,
            detected_issues=issues,
            patterns=patterns,
            quality_score=quality_score
        )

    def _detect_issues(
        self,
        recon_losses: np.ndarray,
        sindy_z_losses: np.ndarray,
        l1_norms: np.ndarray
    ) -> List[TrainingIssue]:
        """Detect common training issues."""
        issues = []

        # Tradeoff conflict: one improving while other degrading
        if len(recon_losses) > 20:
            recon_trend = TrendDetector.is_decreasing(recon_losses[-10:], threshold=-0.005)
            sindy_trend = TrendDetector.is_increasing(sindy_z_losses[-10:], threshold=0.005)

            if recon_trend and sindy_trend:
                issues.append(TrainingIssue.TRADEOFF_CONFLICT)

        # Early plateau (underfitting signal)
        is_plateau, plateau_epoch = TrendDetector.detect_plateau(recon_losses, threshold=1e-4)
        if is_plateau and plateau_epoch < len(recon_losses) * 0.3:
            issues.append(TrainingIssue.EARLY_PLATEAU)

        # Late spike (overfitting/divergence signal)
        if len(recon_losses) > 20:
            early_avg = np.mean(recon_losses[:10])
            late_avg = np.mean(recon_losses[-10:])
            if late_avg > 1.5 * early_avg:
                issues.append(TrainingIssue.LATE_SPIKE)

        # Unstable SINDy coefficients
        if len(l1_norms) > 5 and np.any(l1_norms > 0):
            l1_var = np.var(l1_norms[-5:]) / (np.mean(l1_norms[-5:]) ** 2 + 1e-6)
            if l1_var > 0.5:  # High coefficient of variation
                issues.append(TrainingIssue.UNSTABLE_SINDY)

        # Slow convergence
        early_reduction = np.mean(recon_losses[:5]) / (np.mean(recon_losses[5:10]) + 1e-6)
        if early_reduction < 1.2:
            issues.append(TrainingIssue.SLOW_CONVERGENCE)

        return issues

    def _detect_patterns(
        self,
        epoch_metrics: List[Dict],
        recon_losses: np.ndarray,
        sindy_z_losses: np.ndarray,
        l1_norms: np.ndarray,
        issues: List[TrainingIssue]
    ) -> List[TrainingPattern]:
        """Detect specific training patterns."""
        patterns = []

        # Rapid initial dropoff pattern (healthy learning signal)
        if len(recon_losses) >= 5:
            initial_drop = (recon_losses[0] - np.mean(recon_losses[:3])) / (recon_losses[0] + 1e-6)
            if initial_drop > 0.3:
                patterns.append(TrainingPattern(
                    pattern_type=TrainingPhase.INITIAL_RAPID_DROPOFF.value,
                    severity=initial_drop,
                    epoch_start=0,
                    description="Rapid initial loss reduction indicates good feature learning",
                    recommended_action="Keep current architecture - dynamics seem learnable"
                ))

        # Plateau pattern
        is_plateau, plateau_epoch = TrendDetector.detect_plateau(recon_losses)
        if is_plateau and plateau_epoch > 0:
            patterns.append(TrainingPattern(
                pattern_type=TrainingPhase.PLATEAU.value,
                severity=1.0 - (plateau_epoch / len(recon_losses)),
                epoch_start=plateau_epoch,
                description=f"Training plateaued at epoch {plateau_epoch}",
                recommended_action=self.recommended_actions.get('early_plateau')
            ))

        # Tradeoff conflict pattern
        if TrainingIssue.TRADEOFF_CONFLICT in issues:
            # Find when conflict started
            conflict_start = self._find_conflict_start(recon_losses, sindy_z_losses)
            patterns.append(TrainingPattern(
                pattern_type="tradeoff_emergence",
                severity=0.8,
                epoch_start=conflict_start,
                description="Dynamics and reconstruction objectives pulling in opposite directions",
                recommended_action=self.recommended_actions.get('tradeoff_conflict')
            ))

        # SINDy coefficient instability
        if TrainingIssue.UNSTABLE_SINDY in issues:
            unstable_epochs = np.where(np.var(l1_norms[5:]) > 0.3 * np.mean(l1_norms[5:] ** 2))[0]
            patterns.append(TrainingPattern(
                pattern_type="coeff_instability",
                severity=min(1.0, len(unstable_epochs) / (len(recon_losses) - 5)),
                epoch_start=unstable_epochs[0] if len(unstable_epochs) > 0 else 5,
                description="SINDy coefficients showing high variance during training",
                recommended_action=self.recommended_actions.get('unstable_sindy')
            ))

        return patterns

    def _find_conflict_start(
        self,
        recon_losses: np.ndarray,
        sindy_z_losses: np.ndarray
    ) -> int:
        """Find epoch where tradeoff conflict emerged."""
        if len(recon_losses) < 20:
            return 10

        for i in range(5, len(recon_losses) - 5):
            recon_recent = recon_losses[i:i+5]
            sindy_recent = sindy_z_losses[i:i+5]

            # Check if trends are diverging
            recon_decreasing = TrendDetector.is_decreasing(recon_recent, threshold=-0.005)
            sindy_increasing = TrendDetector.is_increasing(sindy_recent, threshold=0.005)

            if recon_decreasing and sindy_increasing:
                return i - 2

        return 10

    def _compute_quality_score(
        self,
        convergence_speed: str,
        final_state: str,
        issues: List[TrainingIssue],
        patterns: List[TrainingPattern]
    ) -> float:
        """Compute overall training quality score (0-1)."""
        score = 0.5  # Base score

        # Convergence speed bonus/penalty
        if convergence_speed == "fast":
            score += 0.2
        elif convergence_speed == "slow":
            score -= 0.1

        # Final state bonus/penalty
        if final_state == "converged":
            score += 0.2
        elif final_state == "plateaued_early":
            score -= 0.2
        elif final_state == "diverging":
            score -= 0.3

        # Issue penalties
        issue_penalties = {
            TrainingIssue.TRADEOFF_CONFLICT: 0.1,
            TrainingIssue.EARLY_PLATEAU: 0.2,
            TrainingIssue.LATE_SPIKE: 0.2,
            TrainingIssue.UNSTABLE_SINDY: 0.15,
            TrainingIssue.SLOW_CONVERGENCE: 0.1
        }

        for issue in issues:
            score -= issue_penalties.get(issue, 0.05)

        # Pattern bonus (healthy patterns)
        if isinstance(patterns, list):
            healthy_patterns = sum(1 for p in patterns
                                if hasattr(p, 'pattern_type') and
                                p.pattern_type == TrainingPhase.INITIAL_RAPID_DROPOFF.value)
            score += healthy_patterns * 0.05

        return max(0.0, min(1.0, score))



    def get_recommendations(self, insight: TrainingInsight) -> List[Dict[str, str]]:
        """Get actionable recommendations from analysis."""
        recommendations = []

        # From detected issues
        for issue in insight.detected_issues:
            if issue in self.recommended_actions:
                recommendations.append({
                    'issue': issue.value,
                    'action': self.recommended_actions[issue],
                    'priority': 'high' if issue in [TrainingIssue.EARLY_PLATEAU, TrainingIssue.LATE_SPIKE] else 'medium'
                })

        # From patterns
        for pattern in insight.patterns:
            if pattern.recommended_action:
                recommendations.append({
                    'issue': pattern.pattern_type,
                    'action': pattern.recommended_action,
                    'priority': 'high' if pattern.severity > 0.7 else 'medium'
                })

        return sorted(recommendations, key=lambda x: (0 if x['priority'] == 'high' else 1, x['issue']))


# Example usage and test
if __name__ == "__main__":
    # Simulate some training data
    def generate_sample_metrics(convergence="fast", conflict=False):
        n_epochs = 100
        metrics = []

        for i in range(n_epochs):
            if convergence == "fast":
                recon = 1.0 * np.exp(-0.05 * i) + 0.01 * np.random.randn()
            elif convergence == "slow":
                recon = 1.0 / (1 + 0.01 * i) + 0.01 * np.random.randn()
            else:
                recon = 0.5 + 0.01 * np.random.randn()

            if conflict and i > 30:
                sindy = 0.1 + 0.005 * (i - 30) + 0.001 * np.random.randn()
            else:
                sindy = 0.1 / (1 + 0.1 * i)

            metrics.append({
                'reconstruction_loss': max(0.01, recon),
                'sindy_z_loss': max(0.001, sindy)
            })

        return metrics

    analyzer = TrainingCurveAnalyzer()

    print("=== Fast convergence, no conflict ===")
    fast_metrics = generate_sample_metrics(convergence="fast")
    insight = analyzer.analyze(fast_metrics)
    print(f"Convergence: {insight.convergence_speed}")
    print(f"Final state: {insight.final_state}")
    print(f"Quality score: {insight.quality_score:.2f}")

    print("\n=== Slow convergence, tradeoff conflict ===")
    slow_metrics = generate_sample_metrics(convergence="slow", conflict=True)
    insight = analyzer.analyze(slow_metrics)
    print(f"Issues detected: {[i.value for i in insight.detected_issues]}")
    print(f"Quality score: {insight.quality_score:.2f}")
