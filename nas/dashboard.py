"""Interactive NAS Dashboard with real-time progress and user interaction.

Provides:
- Web-based dashboard for monitoring experiments
- WebSocket support for live updates
- User comment/prod interface to guide agent exploration
- Progress visualization and analytics
"""
import json
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from threading import Thread, Lock
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime
import sqlite3


class NASProgressTracker:
    """Track and visualize NAS experiment progress."""

    def __init__(self, tracker_db):
        self.tracker = tracker_db
        self._cache_lock = Lock()
        self._progress_cache = {}

    def get_overall_progress(self) -> Dict[str, Any]:
        """Get aggregated progress across all experiments."""
        stats = self.tracker.get_summary_stats()

        # Calculate additional metrics
        best_recon = self._get_best_metric('reconstruction_loss')
        best_sparse = self._get_best_metric('sparsity_ratio')

        return {
            'total_experiments': stats['total_experiments'],
            'status_breakdown': stats['by_status'],
            'experiments_last_7_days': stats['experiments_last_7_days'],
            'best_reconstruction_loss': best_recon,
            'best_sparsity_ratio': best_sparse,
            'last_updated': datetime.now().isoformat()
        }

    def _get_best_metric(self, metric_name: str):
        """Get best value for a metric across experiments."""
        try:
            results = self.tracker.get_best_experiments(metric_name, n=1)
            if results:
                record = results[0]
                return {
                    'value': record.metrics.get(metric_name),
                    'experiment_id': record.id
                }
        except Exception:
            pass
        return None

    def get_trial_progress(self, trial_id: int) -> Dict[str, Any]:
        """Get detailed progress for a specific trial."""
        record = self.tracker.get_experiment(trial_id)
        if not record:
            return {'error': 'Experiment not found'}

        metrics_history = record.metrics.get('training_history', [])

        return {
            'trial_id': trial_id,
            'name': record.name,
            'status': record.status,
            'config': record.architecture_config,
            'metrics': record.metrics,
            'start_time': record.start_time.isoformat() if record.start_time else None,
            'elapsed_time': (datetime.now() - record.start_time).total_seconds()
                          if record.start_time else 0,
            'git_info': {
                'branch': record.git_branch,
                'commit': record.commit_hash
            }
        }

    def get_live_leaderboard(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """Get current leaderboard of best experiments."""
        records = self.tracker.list_experiments(status='completed', limit=top_n * 2)

        # Sort by reconstruction loss
        sorted_records = sorted(
            [r for r in records if r.metrics],
            key=lambda r: r.metrics.get('reconstruction_loss', float('inf'))
        )[:top_n]

        leaderboard = []
        for i, record in enumerate(sorted_records, 1):
            leaderboard.append({
                'rank': i,
                'experiment_id': record.id,
                'config_latent_dim': record.architecture_config.get('latent_dim'),
                'config_poly_order': record.architecture_config.get('poly_order'),
                'reconstruction_loss': record.metrics.get('reconstruction_loss'),
                'sparsity_ratio': record.metrics.get('sparsity_ratio'),
                'epochs': record.metrics.get('epochs_completed')
            })

        return leaderboard


class AgentInteractionManager:
    """Manage user-agent interaction for guiding exploration."""

    def __init__(self, experiment_tracker):
        self.tracker = experiment_tracker
        self.comments_lock = Lock()
        self._comments_db = sqlite3.connect(
            os.path.join(os.path.dirname(experiment_tracker.db_path), 'agent_comments.db')
        )
        self._init_comments_db()

    def _init_comments_db(self):
        """Initialize comments storage."""
        cursor = self._comments_db.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                user_comment TEXT NOT NULL,
                suggestion_type TEXT,  -- prod, explore_orthogonal, refocus
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                active BOOLEAN DEFAULT TRUE
            )
        """)
        self._comments_db.commit()

    def add_comment(
        self,
        experiment_id: int,
        comment: str,
        suggestion_type: str = 'general'
    ):
        """Add a comment/prod to an agent."""
        with self.comments_lock:
            cursor = self._comments_db.cursor()
            cursor.execute("""
                INSERT INTO agent_comments (experiment_id, user_comment, suggestion_type)
                VALUES (?, ?, ?)
            """, (experiment_id, comment, suggestion_type))
            self._comments_db.commit()

    def get_active_comments(self, experiment_id: int) -> List[Dict[str, Any]]:
        """Get all active comments for an experiment."""
        cursor = self._comments_db.cursor()
        cursor.execute("""
            SELECT * FROM agent_comments
            WHERE experiment_id = ? AND active = TRUE
            ORDER BY timestamp DESC
        """, (experiment_id,))

        return [dict(row) for row in cursor.fetchall()]

    def get_agent_suggestions(self, experiment_id: int) -> List[Dict[str, Any]]:
        """Generate suggestions based on user comments."""
        comments = self.get_active_comments(experiment_id)

        suggestions = []
        for comment in comments:
            if comment['suggestion_type'] == 'explore_orthogonal':
                suggestions.append({
                    'type': 'orthogonal_exploration',
                    'from_comment': comment['user_comment'],
                    'action': 'Suggest exploring related but distinct research directions'
                })
            elif comment['suggestion_type'] == 'refocus':
                suggestions.append({
                    'type': 'refocus',
                    'from_comment': comment['user_comment'],
                    'action': 'Re-evaluate search focus based on user guidance'
                })

        return suggestions

    def archive_comment(self, comment_id: int):
        """Archive a comment (mark as inactive)."""
        with self.comments_lock:
            cursor = self._comments_db.cursor()
            cursor.execute(
                "UPDATE agent_comments SET active = FALSE WHERE id = ?",
                (comment_id,)
            )
            self._comments_db.commit()


class ProgressWebSocketHandler(SimpleHTTPRequestHandler):
    """WebSocket-like handler for real-time progress updates."""

    def do_GET(self):
        """Serve progress data via REST API."""
        if self.path == '/api/progress':
            self.send_progress_overview()
        elif self.path.startswith('/api/trial/'):
            trial_id = int(self.path.split('/')[-1])
            self.send_trial_progress(trial_id)
        elif self.path == '/api/leaderboard':
            self.send_leaderboard()
        else:
            super().do_GET()

    def send_progress_overview(self):
        """Send overall progress JSON."""
        from nas.experiment_tracker import ExperimentTracker
        tracker = ExperimentTracker('nas_experiments.db')
        progress_tracker = NASProgressTracker(tracker)

        data = json.dumps(progress_tracker.get_overall_progress())
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(data.encode())

    def send_trial_progress(self, trial_id: int):
        """Send progress for specific trial."""
        from nas.experiment_tracker import ExperimentTracker
        tracker = ExperimentTracker('nas_experiments.db')
        progress_tracker = NASProgressTracker(tracker)

        data = json.dumps(progress_tracker.get_trial_progress(trial_id))
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(data.encode())

    def send_leaderboard(self):
        """Send current leaderboard."""
        from nas.experiment_tracker import ExperimentTracker
        tracker = ExperimentTracker('nas_experiments.db')
        progress_tracker = NASProgressTracker(tracker)

        data = json.dumps(progress_tracker.get_live_leaderboard())
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(data.encode())


class InteractiveDashboard:
    """Launch interactive web dashboard for NAS experiments."""

    def __init__(self, port: int = 8080, script_dir: str = "."):
        self.port = port
        self.script_dir = script_dir
        self.server: Optional[HTTPServer] = None
        self.thread: Optional[Thread] = None

    def start(self):
        """Start the dashboard server."""
        os.chdir(os.path.join(self.script_dir, 'nas'))

        # Create a temporary directory for static files
        static_dir = '/tmp/nas_dashboard'
        os.makedirs(static_dir, exist_ok=True)

        handler = ProgressWebSocketHandler
        self.server = HTTPServer(('', self.port), handler)

        print(f"\n=== NAS Interactive Dashboard ===")
        print(f"Dashboard running at: http://localhost:{self.port}")
        print("Press Ctrl+C to stop")

        def serve_forever():
            self.server.serve_forever()

        self.thread = Thread(target=serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the dashboard server."""
        if self.server:
            self.server.shutdown()


# Example usage and testing

def demo_dashboard():
    """Demonstrate the interactive dashboard."""
    print("\n=== Interactive Dashboard Demo ===\n")

    # Initialize trackers
    from nas.experiment_tracker import ExperimentTracker
    tracker = ExperimentTracker('nas_experiments.db')

    # Show progress overview
    progress_tracker = NASProgressTracker(tracker)
    overview = progress_tracker.get_overall_progress()

    print("Overall Progress:")
    print(f"  Total experiments: {overview['total_experiments']}")
    print(f"  Experiments last 7 days: {overview['experiments_last_7_days']}")
    print(f"  Best recon loss: {overview['best_reconstruction_loss']}")

    # Show agent interaction manager setup
    agent_mgr = AgentInteractionManager(tracker)
    print("\nAgent interaction ready for comments/prods")

    return tracker


if __name__ == '__main__':
    demo_dashboard()
