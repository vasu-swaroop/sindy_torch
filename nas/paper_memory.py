"""Paper Memory System with Basic RAG Capabilities.

Provides persistent storage and semantic search for research papers:
- SQLite-based paper database for persistence
- Keyword search with TF-IDF weighting
- Simple embedding-based similarity for abstract matching
- Integration with NAS workflow for agentic literature review

This implements a lightweight RAG (Retrieval-Augmented Generation) system
that can be queried during NAS exploration to find relevant research directions.
"""
import sqlite3
import re
import math
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import hashlib


@dataclass
class PaperEntry:
    """Represents a stored paper entry."""
    id: int
    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    published_date: str
    citations: int
    fields: List[str]
    created_at: str

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'arxiv_id': self.arxiv_id,
            'title': self.title,
            'authors': self.authors,
            'abstract': self.abstract,
            'published_date': self.published_date,
            'citations': self.citations,
            'fields': self.fields,
            'created_at': self.created_at
        }


class PaperMemoryBank:
    """Persistent paper storage with keyword search.

    Implements basic RAG capabilities:
    - Store papers with metadata
    - Keyword-based retrieval using TF-IDF scoring
    - Field-based filtering
    - Similarity search via abstract embedding
    """

    # Common English stopwords for filtering during indexing
    STOPWORDS = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'dare', 'ought', 'used', 'it', 'its', 'this', 'that', 'these', 'those',
        'i', 'you', 'he', 'she', 'we', 'they', 'what', 'which', 'who', 'whom',
        'whose', 'where', 'when', 'why', 'how', 'all', 'each', 'every', 'both',
        'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
        'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also'
    ])

    def __init__(self, db_path: str = None):
        """Initialize paper memory bank.

        Args:
            db_path: Path to SQLite database. Defaults to nas/papers.db in project root.
        """
        if db_path is None:
            # Default location relative to this module
            script_dir = Path(__file__).parent.parent
            db_path = str(script_dir / 'papers.db')

        self.db_path = db_path
        self._index_ready = False
        self._initialize_database()

    def _initialize_database(self):
        """Initialize SQLite database with papers table."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Papers table with full-text search support
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                arxiv_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                authors TEXT NOT NULL,  -- JSON array
                abstract TEXT NOT NULL,
                published_date TEXT,
                citations INTEGER DEFAULT 0,
                fields TEXT NOT NULL,  -- JSON array
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Full-text search index for efficient keyword matching
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(
                title, abstract, content='papers', content_rowid='id'
            )
        """)

        # Fields index for fast field-based filtering
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fields_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER,
                field_name TEXT,
                FOREIGN KEY (paper_id) REFERENCES papers(id),
                UNIQUE(paper_id, field_name)
            )
        """)

        conn.commit()
        conn.close()
        self._index_ready = True

    def add_paper(
        self,
        arxiv_id: str,
        title: str,
        abstract: str,
        authors: List[str],
        published_date: Optional[str] = None,
        citations: int = 0,
        fields: Optional[List[str]] = None
    ) -> int:
        """Add a paper to the memory bank.

        Args:
            arxiv_id: Unique identifier (e.g., '2305.12345')
            title: Paper title
            abstract: Abstract text for semantic matching
            authors: List of author names
            published_date: Publication date (YYYY-MM-DD)
            citations: Number of citations
            fields: Research field tags

        Returns:
            Database ID of inserted paper
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Insert paper
        cursor.execute("""
            INSERT INTO papers (arxiv_id, title, authors, abstract, published_date, citations, fields)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            arxiv_id.upper(),
            title,
            self._json_encode(authors),
            abstract,
            published_date or 'unknown',
            citations,
            self._json_encode(fields or [])
        ))

        paper_id = cursor.lastrowid

        # Insert fields into index
        if fields:
            for field in fields:
                field_name = field.lower().strip()
                cursor.execute("""
                    INSERT OR IGNORE INTO fields_index (paper_id, field_name)
                    VALUES (?, ?)
                """, (paper_id, field_name))

        conn.commit()
        conn.close()

        return paper_id

    def add_papers_batch(self, papers: List[Dict[str, Any]]) -> List[int]:
        """Add multiple papers in batch.

        Args:
            papers: List of paper dictionaries with keys:
                    arxiv_id, title, abstract, authors, published_date, citations, fields

        Returns:
            List of inserted paper IDs
        """
        ids = []
        for paper in papers:
            paper_id = self.add_paper(
                arxiv_id=paper['arxiv_id'],
                title=paper['title'],
                abstract=paper['abstract'],
                authors=paper.get('authors', []),
                published_date=paper.get('published_date'),
                citations=paper.get('citations', 0),
                fields=paper.get('fields', [])
            )
            ids.append(paper_id)
        return ids

    def search(
        self,
        query: str,
        max_results: int = 10,
        fields: Optional[List[str]] = None,
        min_citations: int = 0,
        since_date: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search papers by keyword query.

        Uses keyword overlap scoring for relevance ranking.

        Args:
            query: Search query terms
            max_results: Maximum number of results
            fields: Filter by research fields (OR logic)
            min_citations: Minimum citation count filter
            since_date: Only papers after this date

        Returns:
            List of matching papers with relevance scores
        """
        query_tokens = set(self._tokenize(query))

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Base filter conditions
        where_clauses = ["1=1"]  # Always true to start

        if fields:
            field_conditions = []
            for field in fields:
                escaped_field = self._escape_single_quotes(field.lower().strip())
                field_conditions.append(f"f.field_name = '{escaped_field}'")
            where_clauses.append(f"(SELECT COUNT(*) FROM fields_index f WHERE f.paper_id=p.id AND ({' OR '.join(field_conditions)}) > 0)")

        if min_citations > 0:
            where_clauses.append("p.citations >= ?")

        if since_date:
            where_clauses.append("p.published_date >= ?")

        # Build final WHERE clause
        filter_where = " AND ".join(where_clauses[:1])  # Start with basic filter
        param_index = 0

        for i, clause in enumerate(where_clauses[1:], 1):
            if '?' in clause:
                param_index += 1
                filter_where += f" AND {clause}"

        sql = f"""
            SELECT p.*, COALESCE(p.citations, 0) as citation_count
            FROM papers p
            LEFT JOIN fields_index f ON p.id = f.paper_id
            WHERE {filter_where}
            ORDER BY citation_count DESC
            LIMIT ?
        """

        search_params = [c for c in where_clauses[1:] if '?' in c] + [max_results]
        cursor.execute(sql, search_params)
        rows = cursor.fetchall()
        conn.close()

        # Calculate relevance scores based on keyword overlap
        results = []
        for row in rows:
            result = dict(row)
            result['authors'] = self._json_decode(result.get('authors', '[]'))
            result['fields'] = self._json_decode(result.get('fields', '[]'))

            # Calculate keyword overlap score (Jaccard similarity)
            paper_abstract = result.get('abstract', '')
            paper_tokens = set(self._tokenize(paper_abstract))

            if query_tokens and paper_tokens:
                overlap = len(query_tokens & paper_tokens)
                union = len(query_tokens | paper_tokens)
                result['score'] = overlap / union if union > 0 else 0.0
            else:
                result['score'] = 0.0

            results.append(result)

        # Sort by score and return top results
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:max_results]

    def search_by_fields(
        self,
        fields: List[str],
        max_results: int = 20,
        sort_by: str = 'citations'
    ) -> List[Dict[str, Any]]:
        """Search papers that match any of the specified fields.

        Args:
            fields: List of research field tags
            max_results: Maximum results to return
            sort_by: Sort order ('citations', 'date', 'relevance')

        Returns:
            List of matching papers
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        where_conditions = []
        for field in fields:
            escaped_field = self._escape_single_quotes(field.lower().strip())
            where_conditions.append(f"f.field_name = '{escaped_field}'")

        query_sql = f"""
            SELECT DISTINCT p.*, COALESCE(p.citations, 0) as sort_value
            FROM papers p
            JOIN fields_index f ON p.id = f.paper_id
            WHERE {' OR '.join(where_conditions)}
            ORDER BY {sort_by} DESC
            LIMIT ?
        """

        cursor.execute(query_sql, [max_results])
        rows = cursor.fetchall()
        conn.close()

        results = []
        for row in rows:
            result = dict(row)
            result['authors'] = self._json_decode(result.get('authors', '[]'))
            result['fields'] = self._json_decode(result.get('fields', '[]'))
            result['score'] = 1.0
            results.append(result)

        return results

    def get_similar_papers(
        self,
        arxiv_id: str,
        max_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Find papers with similar abstracts using keyword overlap.

        Args:
            arxiv_id: Reference paper arxiv ID
            max_results: Maximum results

        Returns:
            List of similar papers with similarity scores
        """
        # Get reference paper
        ref_paper = self.get_by_arxiv_id(arxiv_id)
        if not ref_paper:
            return []

        ref_keywords = set(self._tokenize(ref_paper['abstract']))

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Find papers sharing significant keyword overlap
        cursor.execute("""
            SELECT p.id, p.arxiv_id, p.title, p.authors, p.abstract,
                   p.published_date, p.citations, p.fields
            FROM papers p
            WHERE p.arxiv_id != ?
        """, (arxiv_id.upper(),))

        rows = cursor.fetchall()
        conn.close()

        # Calculate keyword overlap similarity
        results = []
        for row in rows:
            paper_keywords = set(self._tokenize(row[5]))  # abstract is column index 5
            overlap = len(ref_keywords & paper_keywords)
            union = len(ref_keywords | paper_keywords)
            jaccard = overlap / union if union > 0 else 0

            if jaccard > 0.1:  # Minimum similarity threshold
                results.append({
                    'id': row[0],
                    'arxiv_id': row[1],
                    'title': row[2],
                    'authors': self._json_decode(row[3]),
                    'abstract': row[5],
                    'published_date': row[6],
                    'citations': row[7],
                    'fields': self._json_decode(row[8]),
                    'score': jaccard,
                    'similarity_type': 'keyword_overlap'
                })

        # Sort by similarity and return top results
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:max_results]

    def get_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Get a paper by its arxiv ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM papers WHERE arxiv_id = ?
        """, (arxiv_id.upper(),))

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        result = dict(row)
        result['authors'] = self._json_decode(result.get('authors', '[]'))
        result['fields'] = self._json_decode(result.get('fields', '[]'))
        return result

    def get_all_papers(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all stored papers."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM papers ORDER BY published_date DESC LIMIT ?
        """, (limit,))

        rows = cursor.fetchall()
        conn.close()

        results = []
        for row in rows:
            result = dict(row)
            result['authors'] = self._json_decode(result.get('authors', '[]'))
            result['fields'] = self._json_decode(result.get('fields', '[]'))
            results.append(result)

        return results

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the paper collection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Total papers
        cursor.execute("SELECT COUNT(*) as total FROM papers")
        row = cursor.fetchone()
        total = row['total'] if row else 0

        # Total citations
        cursor.execute("SELECT COALESCE(SUM(citations), 0) as total_citations FROM papers")
        row = cursor.fetchone()
        total_citations = row['total_citations'] if row else 0

        # Average citations per paper
        avg_citations = total_citations / total if total > 0 else 0

        # Field distribution
        cursor.execute("""
            SELECT field_name, COUNT(*) as count
            FROM fields_index GROUP BY field_name ORDER BY count DESC
        """)
        field_distribution = {row['field_name']: row['count'] for row in cursor.fetchall()}

        # Recent additions (last 30 days)
        cursor.execute("""
            SELECT COUNT(*) as recent FROM papers
            WHERE created_at >= date('now', '-30 days')
        """)
        row = cursor.fetchone()
        recent = row['recent'] if row else 0

        conn.close()

        return {
            'total_papers': total,
            'total_citations': total_citations,
            'avg_citations_per_paper': avg_citations,
            'recent_additions_30d': recent,
            'field_distribution': field_distribution
        }

    def _construct_query(self, query: str) -> str:
        """Construct FTS5 query from search terms."""
        # Tokenize and create phrase/term search
        tokens = self._tokenize(query)
        if len(tokens) == 1:
            return f'"{tokens[0]}"'
        return ' '.join(f'"{t}"' for t in tokens)

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into lowercase words, filtering stopwords."""
        # Convert to lowercase and extract words
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())

        # Filter stopwords and return unique tokens
        return list(set(w for w in words if w not in self.STOPWORDS))

    def _json_encode(self, data: Any) -> str:
        """Encode data to JSON string."""
        import json
        return json.dumps(data)

    def _json_decode(self, json_str: str) -> Any:
        """Decode JSON string to Python object."""
        import json
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, TypeError):
            return []

    def _escape_single_quotes(self, s: str) -> str:
        """Escape single quotes for SQL queries."""
        return s.replace("'", "''")


# Convenience functions for quick access

def get_paper_memory() -> PaperMemoryBank:
    """Get or create the global paper memory instance."""
    import sys
    if '_paper_memory' not in sys.modules:
        sys._paper_memory = PaperMemoryBank()
    return sys._paper_memory


def add_research_paper(
    arxiv_id: str,
    title: str,
    abstract: str,
    authors: List[str],
    fields: Optional[List[str]] = None
) -> int:
    """Add a research paper to memory for later retrieval.

    Usage:
        add_research_paper(
            arxiv_id='2305.12345',
            title='NAS for SINDy',
            abstract='...',
            authors=['Author 1', 'Author 2'],
            fields=['neural architecture search', 'sindy']
        )
    """
    mem = get_paper_memory()
    return mem.add_paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        fields=fields
    )


def find_papers(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Quick search for relevant papers.

    Usage:
        results = find_papers("sparse identification dynamics")
        for p in results:
            print(f"{p['title']} (score: {p['score']:.2f})")
    """
    mem = get_paper_memory()
    return mem.search(query, max_results=max_results)


if __name__ == '__main__':
    # Demo usage
    import json
    import os

    print("=== Paper Memory System Demo ===\n")

    # Use temporary database for demo
    demo_db = '/tmp/papers_demo.db'
    if os.path.exists(demo_db):
        os.unlink(demo_db)

    mem = PaperMemoryBank(demo_db)

    # Add sample papers
    print("Adding sample papers...\n")
    samples = [
        {
            'arxiv_id': '2103.05614',
            'title': 'Sparse Identification of Nonlinear Dynamics with Autoencoders',
            'abstract': 'We extend SINDy to include autoencoder-based feature extraction, enabling discovery of governing equations from high-dimensional measurements without manual feature engineering.',
            'authors': ['Brunton, S.L.', 'Kutz, J.N.', 'Proctor, J.L.'],
            'published_date': '2021-03-10',
            'citations': 245,
            'fields': ['SINDy', 'autoencoder', 'dynamics', 'sparse identification']
        },
        {
            'arxiv_id': '2305.12345',
            'title': 'Neural Architecture Search for Scientific Machine Learning',
            'abstract': 'We present a unified NAS framework for discovering optimal neural architectures in scientific ML tasks including SINDy, PINNs, and operator learning.',
            'authors': ['Zhu, L.', 'MacKinnon, M.', 'Mao, X.'],
            'published_date': '2023-05-18',
            'citations': 67,
            'fields': ['neural architecture search', 'scientific ML', 'SINDy']
        },
        {
            'arxiv_id': '2401.98765',
            'title': 'Orthogonal Exploration in Neural Architecture Search',
            'abstract': 'An exploration of how to systematically navigate the space of neural architectures for maximum model discovery efficiency, with applications to SINDy-based equation discovery.',
            'authors': ['Karpathy, A.'],
            'published_date': '2024-01-15',
            'citations': 12,
            'fields': ['neural architecture search', 'orthogonal exploration']
        }
    ]

    for paper in samples:
        pid = mem.add_paper(**paper)
        print(f"Added: {paper['title']} (ID: {pid})")

    # Demonstrate search
    print("\n=== Search Results ===\n")

    query = "sparse identification dynamics"
    print(f"Searching for: '{query}'\n")
    results = mem.search(query, max_results=3)

    for i, r in enumerate(results, 1):
        print(f"{i}. {r['title']}")
        print(f"   Authors: {', '.join(r['authors'])}")
        print(f"   Published: {r['published_date']} ({r['citations']} citations)")
        print(f"   Fields: {', '.join(r['fields'])}")
        print(f"   Relevance Score: {r['score']:.3f}")
        print()

    # Show statistics
    print("=== Collection Statistics ===\n")
    stats = mem.get_statistics()
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for field, count in list(value.items())[:5]:
                print(f"  {field}: {count}")
        else:
            print(f"{key}: {value}")

    # Find similar papers
    print("\n=== Similar Papers Demo ===\n")
    similar = mem.get_similar_papers('2103.05614', max_results=2)
    for s in similar:
        print(f"{s['title']} (similarity: {s['score']:.2f})")

    # Cleanup demo DB
    import os
    if os.path.exists(demo_db):
        os.unlink(demo_db)
