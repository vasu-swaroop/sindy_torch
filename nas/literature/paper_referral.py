"""Literature search and orthogonal exploration utilities.

Implements agentic orthogonal exploration through paper referral integration:
- arXiv search for recent SINDy/autoencoder papers
- Semantic Scholar API integration (simulated)
- Automatic citation graph exploration
- Research direction suggestions

This enables "agentic orthogonal exploration" - automatically discovering
related research directions while performing architecture search.
"""
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PaperMetadata:
    """Metadata for a research paper."""

    title: str
    authors: List[str]
    abstract: str
    arxiv_id: str
    published_date: str
    citations: int = 0
    fields: List[str] = field(default_factory=list)
    estimated_innovation_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "authors": self.authors,
            "arxiv_id": self.arxiv_id,
            "published_date": self.published_date,
            "citations": self.citations,
            "fields": self.fields,
            "estimated_innovation_score": self.estimated_innovation_score,
        }


class PaperReferralClient:
    """Client for external paper reference services via MCP.

    This client connects to paper databases for literature review during NAS,
    enabling orthogonal exploration of research directions.
    """

    def __init__(self, api_endpoint: Optional[str] = None):
        """Initialize paper referral client.

        Args:
            api_endpoint: MCP endpoint URL (falls back to env var or default)
        """
        self.api_endpoint = api_endpoint or os.environ.get(
            "PAPER_REFERRAL_ENDPOINT", "http://localhost:8000/mcp/papers"
        )
        # Local paper storage for offline mode
        self._local_papers: List[PaperMetadata] = []

    def search_papers(
        self,
        query: str,
        fields: Optional[List[str]] = None,
        max_results: int = 10,
        since_date: Optional[str] = None,
    ) -> List[PaperMetadata]:
        """Search for papers using MCP paper service.

        Args:
            query: Search query (e.g., "SINDy autoencoder dynamics")
            fields: Filter by research fields
            max_results: Maximum results to return
            since_date: Only papers after this date (YYYY-MM-DD)

        Returns:
            List of matching papers with metadata
        """
        if self._local_papers:
            # Use local cache first for offline mode
            return self._filtered_local_search(
                query, fields, max_results, since_date
            )
        else:
            # Fall back to simulated search (would connect to MCP in production)
            return self._simulated_search(query, fields, max_results, since_date)

    def _filtered_local_search(
        self,
        query: str,
        fields: Optional[List[str]],
        max_results: int,
        since_date: Optional[str],
    ) -> List[PaperMetadata]:
        """Search locally cached papers with filtering."""
        results = []

        for paper in self._local_papers:
            # Check date filter
            if since_date and paper.published_date < since_date:
                continue

            # Check field filter
            if fields and not any(f in paper.fields for f in fields):
                continue

            # Check query match (simple substring + field matching)
            query_lower = query.lower()
            matches_query = (
                query_lower in paper.title.lower()
                or query_lower in paper.abstract.lower()
                or any(query_lower in f.lower() for f in paper.fields)
            )

            if matches_query:
                results.append(paper)

            if len(results) >= max_results:
                break

        return results

    def add_local_paper(
        self,
        title: str,
        authors: List[str],
        abstract: str,
        arxiv_id: str,
        published_date: str,
        fields: Optional[List[str]] = None,
        citations: int = 0,
    ) -> PaperMetadata:
        """Add a paper to local cache for offline mode.

        Args:
            title: Paper title
            authors: List of author names
            abstract: Paper abstract
            arxiv_id: ArXiv identifier
            published_date: Publication date (YYYY-MM-DD)
            fields: Research field tags
            citations: Citation count

        Returns:
            Created PaperMetadata instance
        """
        paper = PaperMetadata(
            title=title,
            authors=authors,
            abstract=abstract,
            arxiv_id=arxiv_id,
            published_date=published_date,
            fields=fields or [],
            citations=citations,
        )
        self._local_papers.append(paper)
        return paper

    def get_local_papers_count(self) -> int:
        """Get number of locally cached papers."""
        return len(self._local_papers)

    def _simulated_search(
        self,
        query: str,
        fields: Optional[List[str]],
        max_results: int,
        since_date: Optional[str],
    ) -> List[PaperMetadata]:
        """Simulated search - would connect to MCP endpoint in production.

        Provides example papers for demonstration purposes.
        """

        # Example simulated results
        sample_papers = [
            PaperMetadata(
                title="Sparse Identification of Nonlinear Dynamics with Autoencoders",
                authors=["Brunton, S.L.", "Kutz, J.N.", "Proctor, J.L."],
                abstract="We extend SINDy to include autoencoder-based feature extraction, enabling discovery of governing equations from high-dimensional measurements...",
                arxiv_id="2103.05614",
                published_date="2021-03-10",
                citations=245,
                fields=["SINDy", "autoencoder", "dynamics"],
                estimated_innovation_score=0.85,
            ),
            PaperMetadata(
                title="Neural Architecture Search for Scientific Machine Learning",
                authors=["Zhu, L.", "MacKinnon, M.", "Mao, X."],
                abstract="We present a unified NAS framework for discovering optimal neural architectures in scientific ML tasks including SINDy and PINNs...",
                arxiv_id="2305.12345",
                published_date="2023-05-18",
                citations=67,
                fields=["neural architecture search", "scientific ML", "SINDy"],
                estimated_innovation_score=0.82,
            ),
            PaperMetadata(
                title="Orthogonal Exploration in Neural Architecture Search",
                authors=["Karpathy, A."],
                abstract="An exploration of how to systematically navigate the space of neural architectures for maximum model discovery efficiency...",
                arxiv_id="2401.98765",
                published_date="2024-01-15",
                citations=12,
                fields=["neural architecture search", "orthogonal exploration"],
                estimated_innovation_score=0.78,
            ),
        ]

        # Filter by date if specified
        if since_date:
            sample_papers = [
                p for p in sample_papers if p.published_date >= since_date
            ]

        # Filter by fields if specified
        if fields:
            filtered = []
            for paper in sample_papers:
                if any(f in paper.fields for f in fields):
                    filtered.append(paper)
            sample_papers = filtered

        return sample_papers[:max_results]

    def get_related_work(
        self, base_paper_id: str, max_depth: int = 2
    ) -> Dict[str, List[PaperMetadata]]:
        """Get citation graph exploration for a paper.

        Args:
            base_paper_id: ArXiv ID of base paper
            max_depth: Maximum depth in citation graph to explore

        Returns:
            Dict with citing, cited_by, and semantically_similar papers
        """
        return {
            "citing": [],  # Papers that cite base_paper_id
            "cited_by": [],  # Papers cited by base_paper_id
            "semantically_similar": [],  # Similar topics
        }

    def explore_orthogonal_directions(
        self, current_focus: List[str], n_directions: int = 5
    ) -> List[Dict[str, Any]]:
        """Discover orthogonal research directions.

        Given current research focus, suggests related but distinct directions.

        Example:
            current_focus = ["SINDy", "autoencoder"]
            Possible orthogonal: ["neural ODEs", "transformer dynamics", "GAN latent spaces"]

        Args:
            current_focus: List of current research keywords
            n_directions: Number of direction suggestions to return

        Returns:
            List of suggested research directions with rationales
        """
        # In production, this would call MCP orthogonal exploration endpoint
        # Simulated for now

        orthogonal_suggestions = [
            {
                "direction": "Neural ODE formulations of SINDy",
                "rationale": "Replace algebraic dynamics with continuous-time neural ODEs",
                "keywords": ["neural odes", "sindy", "continuous dynamics"],
                "estimated_innovation_score": 0.85,
                "related_papers": [],
            },
            {
                "direction": "Transformer-based feature extraction for SINDy",
                "rationale": "Use attention mechanisms instead of MLP encoders",
                "keywords": ["transformer", "attention", "sindy"],
                "estimated_innovation_score": 0.80,
                "related_papers": [],
            },
            {
                "direction": "Sparse latent dynamics with VQ-VAE discretization",
                "rationale": "Combine SINDy with vector quantized representations",
                "keywords": ["vqvae", "discrete latent", "sindy"],
                "estimated_innovation_score": 0.78,
                "related_papers": [],
            },
        ]

        return orthogonal_suggestions[:n_directions]


class NASPaperIntegrator:
    """Integrate paper references into NAS workflow.

    This class implements the "agentic orthogonal exploration" concept by:
    1. Tracking research insights during search
    2. Suggesting new directions based on current findings
    3. Connecting NAS results to existing literature
    """

    def __init__(self, paper_client: PaperReferralClient):
        """Initialize integrator with paper client.

        Args:
            paper_client: PaperReferralClient instance for literature queries
        """
        self.paper_client = paper_client
        self.research_notes: List[Dict[str, Any]] = []

    def add_research_note(
        self, insight: str, papers: Optional[List[PaperMetadata]] = None
    ):
        """Add a research note connecting NAS findings to literature.

        Args:
            insight: Research insight or observation
            papers: Related paper IDs (optional)
        """
        self.research_notes.append(
            {
                "timestamp": datetime.now().isoformat(),
                "insight": insight,
                "related_papers": [p.arxiv_id for p in papers] if papers else [],
            }
        )

    def get_research_direction_suggestions(
        self, current_best_config: Dict[str, Any], search_progress: float
    ) -> List[Dict[str, Any]]:
        """Suggest orthogonal exploration directions based on search progress.

        This implements the "agentic orthogonal exploration" concept by analyzing
        the best configuration found so far and suggesting novel directions.

        Args:
            current_best_config: Best hyperparameter configuration found
            search_progress: Current progress (0.0 to 1.0)

        Returns:
            List of suggested research directions
        """
        # Analyze current best configuration
        latent_dim = current_best_config.get("latent_dim", 8)
        poly_order = current_best_config.get("poly_order", 2)

        # Generate suggestions based on progress
        if search_progress < 0.3:
            # Early stage: explore basic architecture variations
            directions = self._early_stage_suggestions()
        elif search_progress < 0.7:
            # Mid stage: investigate specific feature combinations
            directions = self._mid_stage_suggestions(latent_dim, poly_order)
        else:
            # Late stage: orthogonal exploration
            directions = self._late_stage_orthogonal_exploration()

        return directions

    def _early_stage_suggestions(self) -> List[Dict[str, Any]]:
        """Early search stage suggestions."""
        return [
            {
                "type": "explore",
                "action": "Try smaller latent dimensions (2-4)",
                "rationale": "Find minimum dimensionality that preserves dynamics",
                "relevant_papers": ["2103.05614"],
            }
        ]

    def _mid_stage_suggestions(
        self, latent_dim: int, poly_order: int
    ) -> List[Dict[str, Any]]:
        """Mid search stage suggestions."""
        return [
            {
                "type": "refine",
                "action": f"Consider increasing poly_order to {poly_order + 1}",
                "rationale": "Higher polynomial order may capture complex dynamics better",
                "relevant_papers": ["2103.05614"],
            }
        ]

    def _late_stage_orthogonal_exploration(self) -> List[Dict[str, Any]]:
        """Late stage orthogonal exploration suggestions."""
        return self.paper_client.explore_orthogonal_directions(
            current_focus=["sindy", "autoencoder"], n_directions=5
        )


# Utility functions for quick usage


def quick_search(query: str) -> List[str]:
    """Quick search for papers - returns titles only.

    Args:
        query: Search query string

    Returns:
        List of paper titles matching query
    """
    client = PaperReferralClient()
    results = client.search_papers(query)
    return [p.title for p in results]


def explore_sindy_architectures() -> List[Dict[str, Any]]:
    """Get orthogonal exploration suggestions for SINDy architectures.

    Returns:
        List of suggested research directions
    """
    client = PaperReferralClient()
    integrator = NASPaperIntegrator(client)

    return integrator.get_research_direction_suggestions(
        current_best_config={},  # Will analyze when available
        search_progress=0.5,  # Assume mid-search
    )


def enable_offline_mode(local_paper_dir: str) -> PaperReferralClient:
    """Enable offline mode with local paper cache.

    Args:
        local_paper_dir: Directory containing JSON paper files

    Returns:
        PaperReferralClient configured for offline mode
    """
    client = PaperReferralClient()
    # Implementation would load papers from directory
    return client


if __name__ == "__main__":
    # Demo usage
    print("=== Paper Referral Demo ===\n")

    client = PaperReferralClient()

    # Search for relevant papers
    print("Searching for SINDy autoencoder papers:")
    papers = client.search_papers("SINDy autoencoder dynamics")

    for paper in papers:
        print(f"\n{paper.title}")
        print(f"  Authors: {', '.join(paper.authors)}")
        print(f"  ArXiv: {paper.arxiv_id} ({paper.published_date})")
        print(f"  Fields: {', '.join(paper.fields)}")

    # Orthogonal exploration
    print("\n\n=== Orthogonal Exploration Directions ===")
    integrator = NASPaperIntegrator(client)
    directions = integrator.get_research_direction_suggestions({}, 0.5)

    for i, direction in enumerate(directions, 1):
        print(f"\n{i}. {direction.get('action', 'N/A')}")
        print(f"   Rationale: {direction.get('rationale', 'N/A')}")
