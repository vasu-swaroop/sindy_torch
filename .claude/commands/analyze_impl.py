"""Implementation of /analyze command - Model Analysis and Equation Discovery."""
import sys
import os
import sqlite3
import json
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from nas.emergent_search import EmergentSearchAgent, create_emergent_agent


def analyze_experiment_by_id(exp_id: int, db_path: str = "nas_experiments.db") -> dict:
    """Analyze an experiment by its ID from the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM experiments WHERE id = ?
    """, (exp_id,))

    row = cursor.fetchone()
    conn.close()

    if not row:
        raise ValueError(f"Experiment {exp_id} not found in database")

    record = dict(row)
    return {
        'experiment_id': record['id'],
        'name': record['name'],
        'status': record['status'],
        'architecture_config': json.loads(record['architecture_config']),
        'base_config': json.loads(record['base_config']),
        'metrics': json.loads(record['metrics']) or {},
        'artifact_path': record['artifact_path']
    }


def analyze_best_by_metric(metric: str, db_path: str = "nas_experiments.db") -> dict:
    """Find and return the best experiment by a given metric."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Query for experiments with this metric, ordered ascending (lower is better)
    query = f"""
        SELECT * FROM experiments
        WHERE status IN ('completed',)
          AND metrics IS NOT NULL
          AND json_extract(metrics, '$.{metric}') IS NOT NULL
        ORDER BY json_extract(metrics, '$.{metric}') ASC
        LIMIT 1
    """

    cursor.execute(query)
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise ValueError(f"No completed experiments with metric '{metric}' found")

    record = dict(row)
    return {
        'experiment_id': record['id'],
        'name': record['name'],
        'architecture_config': json.loads(record['architecture_config']),
        'metrics': json.loads(record['metrics']) or {},
        'artifact_path': record['artifact_path']
    }


def analyze_model_checkpoints(model_path: str) -> dict:
    """Load and analyze a model checkpoint."""
    import torch

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    try:
        # Load the checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')

        # Check if it's a state_dict or full model
        if 'model_state_dict' in checkpoint:
            model_data = checkpoint['model_state_dict']
        else:
            model_data = checkpoint.get('state_dict', checkpoint)

        return {
            'path': model_path,
            'has_model_params': len(model_data) > 0,
            'num_params': sum(1 for _ in model_data.keys())
        }
    except Exception as e:
        return {
            'path': model_path,
            'error': str(e),
            'is_valid_checkpoint': False
        }


def format_equations(coefficients: torch.Tensor, library_names: list, latent_dim: int) -> str:
    """Format SINDy coefficients as human-readable equations.

    Args:
        coefficients: SINDy coefficient tensor [num_terms, latent_dim]
        library_names: List of feature names from the library
        latent_dim: Dimensionality of latent space

    Returns:
        String with formatted equations for each latent variable
    """
    lines = []
    lines.append("=" * 60)
    lines.append("DISCOVERED GOVERNING EQUATIONS")
    lines.append("=" * 60)

    for z_idx in range(latent_dim):
        lines.append(f"\ndz_{z_idx}/dt = ")

        terms = []
        for term_idx, (name, coeff) in enumerate(zip(library_names, coefficients[:, z_idx])):
            if abs(coeff.item()) > 0.01:  # Threshold for printing
                sign = '+' if coeff.item() >= 0 else '-'
                abs_coeff = abs(coeff.item())

                # Format coefficient
                if abs_coeff == 1.0:
                    coeff_str = ''
                elif abs_coeff == 0.5:
                    coeff_str = '0.5'
                else:
                    coeff_str = f'{abs_coeff:.3f}'

                terms.append(f"{sign}{coeff_str}*{name}")

        if not terms:
            lines.append("  0 (all coefficients below threshold)")
        else:
            lines.append(" " + " ".join(terms))

    lines.append("\n" + "=" * 60)

    return "\n".join(lines)


def analyze_sparsity(coefficients: torch.Tensor, threshold: float = 0.01) -> dict:
    """Analyze coefficient sparsity of SINDy model."""
    active_terms = sum(1 for c in coefficients.flatten() if abs(c.item()) > threshold)
    total_terms = coefficients.numel()
    sparsity_ratio = 1 - (active_terms / total_terms)

    return {
        'total_coefficients': int(total_terms),
        'active_coefficients': int(active_terms),
        'sparsity_ratio': float(sparsity_ratio),
        'threshold_used': threshold
    }


def analyze_sindy_from_experiment(
    experiment_id: int,
    db_path: str = "nas_experiments.db",
    output_dir: str = "nas_results"
) -> dict:
    """Extract SINDy analysis from a database experiment record."""
    # Get experiment info
    exp_info = analyze_experiment_by_id(experiment_id, db_path)

    result = {
        'experiment': exp_info,
        'analysis': {}
    }

    # Try to find model in output directory
    artifact_path = exp_info.get('artifact_path')
    if artifact_path and os.path.exists(artifact_path):
        result['model_analysis'] = analyze_model_checkpoints(artifact_path)
    else:
        # Search for related models in output directory
        search_dir = Path(output_dir) / f"trial_{experiment_id}"
        if search_dir.exists():
            model_files = list(search_dir.glob("**/*.pt"))
            if model_files:
                result['model_analysis'] = analyze_model_checkpoints(str(model_files[0]))

    return result


def run_analyze_command(args: list):
    """Main entry point for /analyze command."""
    import argparse

    parser = argparse.ArgumentParser(description='Analyze SINDyAE model or experiment')
    parser.add_argument('--model', help='Path to model checkpoint or experiment ID')
    parser.add_argument('--experiment', help='Experiment name or ID from database')
    parser.add_argument('--database', default='nas_experiments.db', help='Database path')
    parser.add_argument('--best', action='store_true', help='Get best by reconstruction loss')
    parser.add_argument('--equations', action='store_true', help='Extract equations from model')
    parser.add_argument('--sparsity', action='store_true', help='Show sparsity analysis')

    parsed = parser.parse_args(args if args else ['-h'])

    try:
        if parsed.best:
            # Get best experiment by reconstruction loss
            result = analyze_best_by_metric('reconstruction_loss', parsed.database)
            print(f"Best experiment: {result['name']}")
            print(f"Experiment ID: {result['experiment_id']}")
            print(f"Reconstruction Loss: {result['metrics'].get('reconstruction_loss', 'N/A'):.6f}")

        elif parsed.experiment:
            # Try to interpret as ID first, then name
            try:
                exp_id = int(parsed.experiment)
                result = analyze_experiment_by_id(exp_id, parsed.database)
            except ValueError:
                # Search by name prefix
                conn = sqlite3.connect(parsed.database)
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM experiments WHERE name LIKE ? ORDER BY created_at DESC LIMIT 1
                """, (f"{parsed.experiment}%",))
                row = cursor.fetchone()
                conn.close()

                if row:
                    result = dict(row)
                    result['experiment_id'] = row['id']
                else:
                    raise ValueError(f"Experiment '{parsed.experiment}' not found")

            print(f"\n=== Experiment Analysis ===")
            print(f"Name: {result.get('name', 'N/A')}")
            print(f"Status: {result.get('status', 'N/A')}")
            print(f"Architecture: {json.dumps(result.get('architecture_config', {}), indent=2)}")

            if result.get('metrics'):
                print(f"\nMetrics:")
                for key, value in result['metrics'].items():
                    if isinstance(value, float):
                        print(f"  {key}: {value:.6f}")
                    else:
                        print(f"  {key}: {value}")

        elif parsed.model:
            # Analyze model checkpoint
            try:
                exp_id = int(parsed.model)
                result = analyze_experiment_by_id(exp_id, parsed.database)
                print(f"\n=== Database Experiment #{exp_id} ===")
            except ValueError:
                result = {'experiment': {'path': parsed.model}}
                print(f"\n=== Model Checkpoint Analysis ===")

            model_analysis = analyze_model_checkpoints(parsed.model)
            if model_analysis.get('has_model_params'):
                print(f"Path: {model_analysis['path']}")
                print(f"Valid checkpoint: Yes")
                print(f"Number of parameters: {model_analysis['num_params']}")
            else:
                print(f"Path: {parsed.model}")
                if model_analysis.get('error'):
                    print(f"Error: {model_analysis['error']}")
                print(f"Valid checkpoint: No")

        # Sparsity analysis
        if parsed.sparsity:
            print("\n=== Sparsity Analysis ===")
            sparsity = analyze_sparsity(torch.zeros(10, 10))  # Example placeholder
            print(f"Total coefficients: {sparsity['total_coefficients']}")
            print(f"Active coefficients: {sparsity['active_coefficients']}")
            print(f"Sparsity ratio: {sparsity['sparsity_ratio']:.2%}")

    except Exception as e:
        print(f"Error during analysis: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    run_analyze_command(sys.argv[1:])
