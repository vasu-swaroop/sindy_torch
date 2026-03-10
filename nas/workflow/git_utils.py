"""Git workflow utilities for experiment management.

Provides automated git operations for NAS:
- Create experiment branches automatically
- Track commit hashes for reproducibility
- Compare and merge experiments
- Tag successful runs
"""
import subprocess
import hashlib
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class GitInfo:
    """Current git repository state."""

    branch: str
    commit_hash: str
    commit_message: str
    dirty: bool  # True if working tree has uncommitted changes


class GitWorkflow:
    """Automated git workflow for experiment management.

    Branch naming convention: <prefix>_<exp_id>_<config_hash_short>
    Example: exp_123_a1b2c3d4

    Tags follow pattern: {tag_type}/exp_{id}/{commit_hash}_{suffix}
    """

    PREFIX_EXPERIMENT = "exp"
    TAG_SUCCESS = "success"
    TAG_SEARCH = "search"

    def __init__(self, script_dir: str = "."):
        """Initialize git workflow.

        Args:
            script_dir: Directory where git operations should be performed
        """
        self.script_dir = script_dir

    def get_git_info(self) -> GitInfo:
        """Get current repository state.

        Returns:
            GitInfo with branch, commit hash, message, and dirty status
        """
        try:
            # Get branch name
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            branch = result.stdout.strip()

            # Get commit hash and message
            result = subprocess.run(
                ["git", "log", "-1", "--format=%H|%s"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            commit_hash, commit_message = result.stdout.strip().split("|", 1)

            # Check if working tree is dirty
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            dirty = bool(result.stdout.strip())

            return GitInfo(
                branch=branch,
                commit_hash=commit_hash[:8],  # Short hash
                commit_message=commit_message,
                dirty=dirty,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Git operation failed: {e}")

    def create_experiment_branch(
        self,
        experiment_id: int,
        base_config_hash: str,
        description: Optional[str] = None,
    ) -> str:
        """Create a new branch for an experiment.

        Args:
            experiment_id: Unique experiment identifier
            base_config_hash: Hash of the base configuration
            description: Optional description for commit message

        Returns:
            Created branch name

        Raises:
            RuntimeError: If working tree has uncommitted changes
        """
        git_info = self.get_git_info()

        if git_info.dirty:
            raise RuntimeError(
                "Cannot create experiment branch with uncommitted changes. "
                "Please commit or stash your changes first."
            )

        # Create unique branch name
        config_hash_short = base_config_hash[:8]
        branch_name = f"{self.PREFIX_EXPERIMENT}_{experiment_id}_{config_hash_short}"

        try:
            # Create branch from current HEAD
            subprocess.run(
                ["git", "checkout", "-b", branch_name],
                cwd=self.script_dir,
                check=True,
                capture_output=True,
            )

            return branch_name

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to create branch: {e}")

    def cleanup_experiment_branch(self, experiment_id: int):
        """Delete an experiment branch after completion.

        Args:
            experiment_id: ID of experiment whose branches to delete
        """
        try:
            result = subprocess.run(
                ["git", "branch", "-a", f"{self.PREFIX_EXPERIMENT}_{experiment_id}*"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )

            branches = [
                line.strip().replace("*", "")
                for line in result.stdout.strip().split("\n")
                if line.strip() and not line.startswith("*")
            ]

            for branch in branches:
                subprocess.run(
                    ["git", "branch", "-D", branch],
                    cwd=self.script_dir,
                    capture_output=True,
                    check=False,
                )

        except subprocess.CalledProcessError as e:
            print(f"Warning: Could not list branches: {e}")

    def get_experiment_branches(
        self, experiment_id: Optional[int] = None
    ) -> List[str]:
        """List experiment branches matching pattern.

        Args:
            experiment_id: Optional filter for specific experiment

        Returns:
            List of branch names matching exp_* pattern
        """
        try:
            pattern = f"{self.PREFIX_EXPERIMENT}"
            if experiment_id:
                pattern += f"_{experiment_id}*"

            result = subprocess.run(
                ["git", "branch", "-a", pattern],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )

            branches = [
                line.strip().lstrip("*").strip()
                for line in result.stdout.strip().split("\n")
                if line.strip()
            ]

            return branches

        except subprocess.CalledProcessError as e:
            print(f"Warning: Could not list experiment branches: {e}")
            return []

    def tag_experiment(
        self,
        experiment_id: int,
        tags: Optional[List[str]] = None,
    ):
        """Tag an experiment commit for future reference.

        Args:
            experiment_id: Experiment identifier
            tags: Additional tags to apply
        """
        git_info = self.get_git_info()

        # Create tag name
        tag_name = f"{self.TAG_SEARCH}/exp_{experiment_id}/{git_info.commit_hash}"

        default_tags = [f"exp-{experiment_id}", self.TAG_SUCCESS]

        all_tags = set(default_tags) | (set(tags) if tags else set())

        try:
            for tag in all_tags:
                full_tag = f"{tag_name}_{tag}"
                subprocess.run(
                    ["git", "tag", full_tag],
                    cwd=self.script_dir,
                    check=True,
                    capture_output=True,
                )

        except subprocess.CalledProcessError as e:
            print(f"Warning: Could not create tags: {e}")

    def compare_commits(
        self, commit1: str, commit2: str
    ) -> Dict[str, Any]:
        """Compare two commits for differences.

        Args:
            commit1: First commit hash
            commit2: Second commit hash

        Returns:
            Dict with changes list and line statistics
        """
        try:
            # Get list of changed files
            result = subprocess.run(
                ["git", "diff", "--name-status", commit1, commit2],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )

            changes = []
            for line in result.stdout.strip().split("\n"):
                if line:
                    parts = line.split("\t")
                    status = parts[0]
                    filepath = parts[1] if len(parts) > 1 else ""
                    changes.append({"status": status, "file": filepath})

            # Count lines added/removed
            diff_result = subprocess.run(
                ["git", "diff", "--stat", commit1, commit2],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )

            stats_summary: Dict[str, int] = {}
            for line in diff_result.stdout.strip().split("\n"):
                if "-" in line:  # Lines with insertions/deletions
                    parts = line.split()
                    for part in parts:
                        if "+" in part or "-" in part:
                            num = int(part.strip("+-" ))
                            stats_summary["lines_changed"] = (
                                stats_summary.get("lines_changed", 0) + num
                            )

            return {
                "commit1": commit1,
                "commit2": commit2,
                "changes": changes,
                **stats_summary,
            }

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to compare commits: {e}")

    def cherry_pick_experiment(
        self,
        experiment_id: int,
        source_branch: str,
        target_branch: str = "master",
    ) -> bool:
        """Cherry-pick an experiment branch onto master.

        Args:
            experiment_id: Experiment identifier (for logging)
            source_branch: Branch to cherry-pick from
            target_branch: Target branch (default: master)

        Returns:
            True if cherry-pick succeeded, False otherwise
        """
        git_info = self.get_git_info()

        if git_info.branch != target_branch:
            print(
                f"Warning: Not on {target_branch} branch. Current: {git_info.branch}"
            )

        try:
            # Checkout target branch
            subprocess.run(
                ["git", "checkout", target_branch],
                cwd=self.script_dir,
                check=True,
                capture_output=True,
            )

            # Pull latest to ensure up-to-date
            subprocess.run(
                ["git", "pull", "origin", target_branch],
                cwd=self.script_dir,
                check=False,  # Don't fail if no remote
                capture_output=True,
            )

            # Cherry-pick commits from source branch
            result = subprocess.run(
                ["git", "cherry-pick", f"{source_branch}..{target_branch}"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
            )

            if result.returncode == 0:
                return True
            else:
                print(
                    f"Cherry-pick resulted in conflicts or errors. Output:\n{result.stdout}\n{result.stderr}"
                )
                # Clean up any partial cherry-pick
                subprocess.run(
                    ["git", "cherry-pick", "--abort"],
                    cwd=self.script_dir,
                    capture_output=True,
                )
                return False

        except subprocess.CalledProcessError as e:
            print(f"Cherry-pick failed: {e}")
            return False

    def reset_to_commit(self, commit_hash: str, hard: bool = True):
        """Reset current branch to a specific commit.

        Args:
            commit_hash: Target commit hash
            hard: If True, also reset working directory
        """
        try:
            mode = "--hard" if hard else ""
            subprocess.run(
                ["git", "reset", mode, commit_hash],
                cwd=self.script_dir,
                check=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to reset to commit {commit_hash}: {e}")

    def show_commit_diff_config(
        self, experiment_id: int
    ) -> Dict[str, Any]:
        """Show configuration differences between experiments.

        Args:
            experiment_id: Experiment ID to analyze

        Returns:
            Dict with commits list and config differences
        """
        try:
            result = subprocess.run(
                ["git", "log", "--oneline", "-10", "--grep=exp"],
                cwd=self.script_dir,
                capture_output=True,
                text=True,
                check=True,
            )

            commits = [line.split()[0] for line in result.stdout.strip().split("\n")[:5]]

            diffs = []
            for commit in commits[1:]:
                diff = self.compare_commits(commit, commits[0])
                diffs.append({"commit": commit, "changes": diff.get("changes", [])})

            return {
                "experiment_id": experiment_id,
                "commits": commits,
                "config_differences": diffs,
            }

        except subprocess.CalledProcessError as e:
            print(f"Warning: Could not analyze commit history: {e}")
            return {"experiment_id": experiment_id, "error": str(e)}


def hash_config(config: dict) -> str:
    """Generate unique hash for a configuration.

    Args:
        config: Dictionary configuration to hash

    Returns:
        16-character hex hash string
    """
    config_str = str(sorted(config.items()))
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


def generate_experiment_name(
    algo_type: str, arch_params: dict, seed: Optional[int] = None
) -> str:
    """Generate a descriptive experiment name.

    Args:
        algo_type: Algorithm type (e.g., 'bayesian', 'evolutionary')
        arch_params: Architecture parameters dict
        seed: Optional random seed

    Returns:
        Formatted experiment name string
    """
    # Extract key parameters
    latent_dim = arch_params.get("latent_dim", "N/A")
    poly_order = arch_params.get("poly_order", "N/A")

    name_parts = [
        algo_type,
        f"lat{latent_dim}",
        f"poly{poly_order}",
    ]

    if seed is not None:
        name_parts.append(f"s{seed}")

    timestamp = datetime.now().strftime("%m%d_%H%M")
    name_parts.append(timestamp)

    return "_".join(name_parts)


def format_experiment_branch(branch_name: str) -> Dict[str, Any]:
    """Parse experiment branch name into components.

    Args:
        branch_name: Branch name in format exp_<id>_<hash>

    Returns:
        Dict with parsed components or error info
    """
    # Format: exp_<id>_<config_hash>
    parts = branch_name.split("_")

    if len(parts) < 3 or parts[0] != "exp":
        return {"valid": False, "error": "Invalid format"}

    try:
        experiment_id = int(parts[1])
        config_hash = "_".join(parts[2:])

        return {
            "valid": True,
            "experiment_id": experiment_id,
            "config_hash": config_hash,
            "branch_name": branch_name,
        }
    except ValueError:
        return {"valid": False, "error": "Invalid experiment ID"}


# Utility functions for quick commands


def list_experiments():
    """List all experiment branches."""
    workflow = GitWorkflow(".")
    branches = workflow.get_experiment_branches()
    print("\nExperiment branches:")
    print("-" * 50)
    for branch in branches:
        print(f"  {branch}")
    print()


def clean_experiments(prefix="exp"):
    """Clean up old experiment branches.

    Keeps only the most recent experiments.
    """
    workflow = GitWorkflow(".")
    all_exp_branches = workflow.get_experiment_branches()

    # Keep only recent experiments (last 10)
    keep_count = 10

    for branch in all_exp_branches[keep_count:]:
        print(f"Removing: {branch}")
        workflow.cleanup_experiment_branch(branch.split("_")[1])


if __name__ == "__main__":
    # Test git utilities
    workflow = GitWorkflow(".")

    print("\n=== Current Repository State ===")
    info = workflow.get_git_info()
    print(f"Branch: {info.branch}")
    print(f"Commit: {info.commit_hash}")
    print(f"Dirty: {info.dirty}")

    print("\n=== Available Experiment Branches ===")
    branches = workflow.get_experiment_branches()
    for branch in branches:
        print(f"  {branch}")
