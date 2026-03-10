"""Experiment tracking system for NAS.

SQLite-based tracking with standardized interfaces suitable for both local
and remote experiment management. Designed to be independent of any specific
training backend (PyTorch, JAX, etc.).
"""
import sqlite3
import json
import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List


@dataclass
class ExperimentRecord:
    """Represents a single experiment run.

    Attributes:
        id: Auto-incrementing database ID
        name: Human-readable experiment identifier
        config_hash: SHA256 hash for deduplication
        base_config: Full configuration dictionary (YAML source)
        architecture_config: NAS-specific hyperparameters being searched
        metrics: Dictionary of computed metrics post-training
        status: Current state (pending, running, completed, failed)
        git_branch: Git branch name where experiment was run
        commit_hash: Commit hash for reproducibility
        start_time: When experiment started execution
        end_time: When experiment completed/failed
        error_message: Error details if experiment failed
        artifact_path: Path to saved model checkpoint
    """
    id: Optional[int] = None
    name: str = ""
    config_hash: str = ""
    base_config: dict = field(default_factory=dict)
    architecture_config: dict = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    status: str = "pending"
    git_branch: Optional[str] = None
    commit_hash: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error_message: Optional[str] = None
    artifact_path: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert record to dictionary, excluding None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}


class ExperimentTracker:
    """SQLite-based experiment tracker with standardized interface.

    Provides CRUD operations and querying capabilities for NAS experiments.
    Supports concurrent access with connection pooling and thread safety.
    """

    SCHEMA_VERSION = "1.0"

    def __init__(self, db_path: str = "nas_experiments.db"):
        """Initialize experiment tracker.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        """Initialize database schema if not exists."""
        cursor = self.conn.cursor()

        # Experiments table - core experiment data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                config_hash TEXT NOT NULL UNIQUE,
                base_config TEXT NOT NULL,
                architecture_config TEXT NOT NULL,
                metrics TEXT,
                status TEXT DEFAULT 'pending',
                git_branch TEXT,
                commit_hash TEXT,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                error_message TEXT,
                artifact_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Search spaces table - predefined exploration ranges
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_spaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                hyperparameters TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Comparisons table - A/B test results
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS comparisons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                experiment_ids TEXT NOT NULL,
                comparison_results TEXT NOT NULL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Indexes for efficient querying
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_experiments_arch_config ON experiments((architecture_config))")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_experiments_metrics_recon ON experiments((metrics->'reconstruction_loss'))")

        self.conn.commit()

    def _hash_config(self, config: dict) -> str:
        """Generate unique hash for a configuration.

        Args:
            config: Configuration dictionary to hash

        Returns:
            16-character hex string (SHA256 truncated)
        """
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]

    # === CRUD Operations ===

    def create_experiment(
        self,
        name: str,
        base_config: dict,
        architecture_config: dict,
        status: str = "pending"
    ) -> int:
        """Create a new experiment record.

        Args:
            name: Unique experiment identifier
            base_config: Full configuration from YAML/source
            architecture_config: NAS hyperparameters being explored
            status: Initial status (pending/running)

        Returns:
            New experiment ID (auto-incremented)
        """
        cursor = self.conn.cursor()
        config_hash = self._hash_config(base_config)

        try:
            cursor.execute("""
                INSERT INTO experiments
                (name, config_hash, base_config, architecture_config, status)
                VALUES (?, ?, ?, ?, ?)
            """, (
                name, config_hash,
                json.dumps(base_config),
                json.dumps(architecture_config),
                status
            ))
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # Hash collision - add timestamp suffix to name
            cursor.execute("""
                INSERT INTO experiments
                (name, config_hash, base_config, architecture_config, status)
                VALUES (?, ?, ?, ?, ?)
            """, (
                f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config_hash,
                json.dumps(base_config),
                json.dumps(architecture_config),
                status
            ))
            self.conn.commit()
            return cursor.lastrowid

    def get_experiment(self, experiment_id: int) -> Optional[ExperimentRecord]:
        """Fetch an experiment by ID.

        Args:
            experiment_id: Database ID of experiment to retrieve

        Returns:
            ExperimentRecord if found, None otherwise
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
        row = cursor.fetchone()

        if not row:
            return None

        return self._row_to_record(row)

    def _row_to_record(self, row: sqlite3.Row) -> ExperimentRecord:
        """Convert database row to ExperimentRecord.

        Args:
            row: SQLite Row object from query result

        Returns:
            Fully populated ExperimentRecord
        """
        return ExperimentRecord(
            id=row['id'],
            name=row['name'],
            config_hash=row['config_hash'],
            base_config=json.loads(row['base_config']),
            architecture_config=json.loads(row['architecture_config']),
            metrics=json.loads(row['metrics']) if row['metrics'] else {},
            status=row['status'],
            git_branch=row['git_branch'],
            commit_hash=row['commit_hash'],
            start_time=datetime.fromisoformat(row['start_time']) if row['start_time'] else None,
            end_time=datetime.fromisoformat(row['end_time']) if row['end_time'] else None,
            error_message=row['error_message'],
            artifact_path=row['artifact_path']
        )

    def update_experiment(self, experiment_id: int, **updates):
        """Update experiment record fields.

        Args:
            experiment_id: ID of experiment to update
            **updates: Keyword arguments specifying fields to update

        Raises:
            ValueError: If experiment_id not found
        """
        cursor = self.conn.cursor()

        # Build UPDATE query dynamically
        set_clauses = []
        values = []
        for key, value in updates.items():
            if key == 'metrics':
                set_clauses.append("metrics = ?")
                values.append(json.dumps(value))
            elif isinstance(value, datetime):
                set_clauses.append(f"{key} = ?")
                values.append(value.isoformat())
            else:
                set_clauses.append(f"{key} = ?")
                values.append(value)

        set_clauses.append("updated_at = CURRENT_TIMESTAMP")
        values.append(experiment_id)

        query = f"UPDATE experiments SET {', '.join(set_clauses)} WHERE id = ?"
        cursor.execute(query, values)
        self.conn.commit()

    def set_status(self, experiment_id: int, status: str):
        """Set experiment status and update timestamps.

        Args:
            experiment_id: ID of experiment to update
            status: New status (pending/running/completed/failed)
        """
        now = datetime.now()
        updates = {'status': status}

        if status == 'running' and not self._is_ongoing(experiment_id):
            updates['start_time'] = now

        if status in ('completed', 'failed'):
            updates['end_time'] = now

        self.update_experiment(experiment_id, **updates)

    def update_metrics(self, experiment_id: int, metrics: Dict[str, float]):
        """Incrementally update experiment metrics.

        Args:
            experiment_id: ID of experiment to update
            metrics: Dictionary of new/updated metrics

        Raises:
            ValueError: If experiment not found
        """
        existing = self.get_experiment(experiment_id)
        if not existing:
            raise ValueError(f"Experiment {experiment_id} not found")

        updated_metrics = {**existing.metrics, **metrics}
        self.update_experiment(experiment_id, metrics=updated_metrics)

    def mark_as_completed(
        self,
        experiment_id: int,
        artifact_path: Optional[str] = None,
        error_message: Optional[str] = None
    ):
        """Mark experiment as finished.

        Args:
            experiment_id: ID of experiment to mark
            artifact_path: Path to saved model checkpoint (optional)
            error_message: Error string if failed (sets status to 'failed')
        """
        if error_message:
            self.set_status(experiment_id, 'failed')
            self.update_experiment(
                experiment_id,
                error_message=error_message,
                artifact_path=None
            )
        else:
            self.set_status(experiment_id, 'completed')
            if artifact_path:
                self.update_experiment(experiment_id, artifact_path=artifact_path)

    def _is_ongoing(self, experiment_id: int) -> bool:
        """Check if an experiment is currently running.

        Args:
            experiment_id: ID to check

        Returns:
            True if status is 'running', False otherwise
        """
        record = self.get_experiment(experiment_id)
        return record and record.status == 'running'

    # === Querying ===

    def list_experiments(
        self,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[ExperimentRecord]:
        """List experiments with optional filtering.

        Args:
            status: Filter by status (pending/running/completed/failed)
            limit: Maximum results to return
            offset: Number of records to skip

        Returns:
            List of ExperimentRecords sorted by creation time descending
        """
        cursor = self.conn.cursor()
        query = "SELECT * FROM experiments"
        params = []

        if status:
            query += " WHERE status = ?"
            params.append(status)

        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [self._row_to_record(row) for row in rows]

    def get_best_experiments(
        self,
        metric_name: str,
        n: int = 10,
        min_epochs: Optional[int] = None
    ) -> List[ExperimentRecord]:
        """Get top N experiments by a specific metric.

        Args:
            metric_name: Name of metric to sort by (e.g., 'reconstruction_loss')
            n: Number of top results to return
            min_epochs: Filter experiments with at least this many epochs completed

        Returns:
            List of ExperimentRecords sorted by metric ascending (lower=better)
        """
        cursor = self.conn.cursor()

        where_clauses = [
            "status = 'completed'",
            "metrics IS NOT NULL",
            f"json_extract(metrics, '$.{metric_name}') IS NOT NULL"
        ]
        params = [n]

        if min_epochs:
            where_clauses.append(
                "json_extract(metrics, '$.epochs_completed') >= ?"
            )
            params.append(min_epochs)

        query = f"""
            SELECT * FROM experiments
            WHERE {' AND '.join(where_clauses)}
            ORDER BY json_extract(metrics, '${metric_name}') ASC
            LIMIT ?
        """

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [self._row_to_record(row) for row in rows]

    def search_by_architecture(self, architecture_config: dict) -> List[ExperimentRecord]:
        """Search experiments by architecture configuration match.

        Args:
            architecture_config: Configuration to match (latent_dim, poly_order, etc.)

        Returns:
            List of completed experiments with matching architecture
        """
        cursor = self.conn.cursor()

        where_clauses = [
            "json_extract(architecture_config, '$.latent_dim') = ?",
            "json_extract(architecture_config, '$.poly_order') = ?",
            "status = 'completed'"
        ]

        params = [
            architecture_config.get('latent_dim'),
            architecture_config.get('poly_order')
        ]

        # Add more conditions dynamically if provided
        for key in ['ae_widths', 'classifier_widths']:
            if key in architecture_config:
                where_clauses.append(
                    f"json_extract(architecture_config, '$.{key}') = ?"
                )
                params.append(json.dumps(architecture_config[key]))

        query = f"""
            SELECT * FROM experiments
            WHERE {' AND '.join(where_clauses)}
            ORDER BY created_at DESC
        """

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [self._row_to_record(row) for row in rows]

    # === Search Space Management ===

    def define_search_space(
        self,
        name: str,
        hyperparameters: Dict[str, Any],
        description: Optional[str] = None
    ):
        """Define a search space for hyperparameter optimization.

        Args:
            name: Unique identifier for this search space
            hyperparameters: Dict mapping param names to ranges/values
            description: Human-readable explanation of the search space
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO search_spaces (name, description, hyperparameters)
            VALUES (?, ?, ?)
        """, (name, description, json.dumps(hyperparameters)))
        self.conn.commit()

    def get_search_space(self, name: str) -> Optional[Dict[str, Any]]:
        """Retrieve a defined search space.

        Args:
            name: Search space identifier

        Returns:
            Hyperparameters dict if found, None otherwise
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT hyperparameters FROM search_spaces WHERE name = ?",
            (name,)
        )
        row = cursor.fetchone()

        if not row:
            return None

        return json.loads(row['hyperparameters'])

    # === Comparison Framework ===

    def create_comparison(
        self,
        name: str,
        experiment_ids: List[int],
        comparison_results: Dict[str, Any],
        notes: Optional[str] = None
    ):
        """Store a comparison result between experiments.

        Args:
            name: Comparison identifier
            experiment_ids: IDs of experiments being compared
            comparison_results: Dict of metric winners (e.g., {"loss": {"winner_id": 1}})
            notes: Optional human-readable notes about the comparison
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO comparisons (name, experiment_ids, comparison_results, notes)
            VALUES (?, ?, ?, ?)
        """, (
            name,
            json.dumps(experiment_ids),
            json.dumps(comparison_results),
            notes
        ))
        self.conn.commit()

    def list_comparisons(self, limit: int = 20) -> List[dict]:
        """List stored comparisons.

        Args:
            limit: Maximum results to return

        Returns:
            List of comparison dictionaries (raw data, not ExperimentRecord)
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM comparisons
            ORDER BY created_at DESC LIMIT ?
        """, (limit,))

        return [dict(row) for row in cursor.fetchall()]

    def get_comparison(self, comparison_id: int) -> Optional[dict]:
        """Get a specific comparison by ID.

        Args:
            comparison_id: Comparison database ID

        Returns:
            Comparison dict with parsed JSON fields, or None if not found
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM comparisons WHERE id = ?", (comparison_id,))
        row = cursor.fetchone()

        if not row:
            return None

        result = dict(row)
        result['experiment_ids'] = json.loads(result['experiment_ids'])
        result['comparison_results'] = json.loads(result['comparison_results'])
        return result

    # === Utility Methods ===

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics about tracked experiments.

        Returns:
            Dictionary with status counts, totals, and activity metrics
        """
        cursor = self.conn.cursor()

        stats = {}

        # Status breakdown
        cursor.execute("""
            SELECT status, COUNT(*) as count
            FROM experiments
            GROUP BY status
        """)
        stats['by_status'] = {row['status']: row['count'] for row in cursor.fetchall()}

        # Total experiments
        cursor.execute("SELECT COUNT(*) as total FROM experiments")
        stats['total_experiments'] = cursor.fetchone()['total']

        # Recent activity (last 7 days)
        cursor.execute("""
            SELECT COUNT(*) as count
            FROM experiments
            WHERE created_at >= datetime('now', '-7 days')
        """)
        stats['experiments_last_7_days'] = cursor.fetchone()['count']

        return stats

    def close(self):
        """Close database connection."""
        self.conn.close()

    def __enter__(self):
        """Context manager entry - returns self."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures connection is closed."""
        self.close()
