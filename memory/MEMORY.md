# SINDy Torch Project Memory

## Autoresearch Program Instructions (Added 2026-03-14)

**Integration:** CLAUDE.md and program.md have been merged into system instructions.

The autoresearch mode enables autonomous model discovery through iterative experimentation:

### Core Concepts
- **Fixed budget**: Each experiment runs for exactly 5 minutes wall clock time
- **Single file modification**: Only `train.py` is modified (never `prepare.py`)
- **Objective metric**: Minimize val_bpb (bits per byte)
- **Simplicity criterion**: Prefer simpler code when improvements are comparable
- **Autonomous loop**: Runs indefinitely until manually stopped

### Experiment Protocol
1. Create branch: `git checkout -b autoresearch/<date-tag>`
2. Establish baseline with unmodified training script
3. Iterate: modify train.py → commit → run → evaluate → keep/discard
4. Log results to `results.tsv` (untracked file)

### What's Allowed
- Any modification to `train.py`: architecture, optimizer, hyperparameters, batch size
- Use existing packages from `pyproject.toml` only

### What's Forbidden
- Modify `prepare.py` - contains fixed evaluation and constants
- Add new dependencies/packages
- Change the evaluation harness (`evaluate_bpb` function)

### Decision Criteria
- **Keep**: val_bpb improves (lower is better)
- **Discard**: val_bpb equal or worse, OR crash with fundamental issue
- **Simplification win**: Same/better results with less code - always prefer

---

## NAS Module Modular Restructuring (2026-03-10)

### COMPLETE MODULAR REFACTORING

The NAS module has been fully refactored into an independent, pip-installable repository with separation of concerns.

**MODULAR STRUCTURE:**
```
nas/
├── core/                      # Pure search algorithms (no external deps)
│   ├── base.py               # HyperparameterRange, SearchSpace, BaseSearchAlgorithm
│   └── algorithms.py         # GridSearch, RandomSearch, BayesianOptimization, EvolutionarySearch, SINDySpecificSearch
├── spaces/                    # Search space definitions
│   └── sindy_spaces.py       # Basic, Full, Classification, Emergent spaces
├── storage/                   # SQLite experiment tracking layer
│   └── experiment_tracker.py # Experiment CRUD and queries
├── adapters/sindy/            # PyTorch/SINDyAE integration
│   ├── interface.py          # Abstract adapters (SINDyModelAdapter, SINDyTrainerAdapter)
│   └── pytorch_trainer.py    # Concrete PyTorch implementation
├── execution/                 # High-level agent orchestration
│   └── agent.py              # NASAgent, AgentConfig, BatchSearchRunner
├── workflow/                  # Git workflow utilities (renamed from git_utils)
│   └── git_utils.py          # GitWorkflow, branch management, experiment tagging
├── analysis/                  # Comparison framework (renamed from comparison.py)
│   └── comparison.py         # ArchitectureComparator, MetricsDashboard, Pareto analysis
├── emergent/                  # Emergent architecture operators
│   ├── operators.py          # 8 mutation operators for non-traditional NAS
│   └── agent.py              # EmergentSearchAgent, EmergentEvolutionaryAgent
├── literature/                # Paper referral and orthogonal exploration
│   └── paper_referral.py     # PaperReferralClient, NASPaperIntegrator
├── __init__.py               # Unified exports (backward + new modular)
├── search_algorithms.py      # Re-exports from nas.core.* (backward compat)
├── experiment_tracker.py     # Re-exports from nas.storage.* (backward compat)
└── emergent_search.py        # Re-exports from nas.emergent.* (backward compat)

LEGACY MODULES RE-EXPORTING:
- git_utils.py -> nas.workflow.git_utils
- comparison.py -> nas.analysis.comparison
- paper_referral.py -> nas.literature.paper_referral

### SEARCH ALGORITHMS (nas.core.algorithms)
All search strategies migrated to core module:
1. **GridSearch** - Exhaustive enumeration of discrete spaces
2. **RandomSearch** - Baseline sampling with statistics tracking
3. **BayesianOptimization** - UCB acquisition function for efficient search
4. **EvolutionarySearch** - Genetic algorithm with crossover/mutation
5. **SINDySpecificSearch** - Domain-knowledge guided search

### SEARCH SPACES (nas.spaces.sindy_spaces)
Factory pattern for standard spaces:
- `create_sindy_basic()` - latent_dim, poly_order, sine/exp flags
- `create_sindy_full()` - + autoencoder widths and activation
- `create_classification_sindy()` - + classification head params
- `create_emergent_basic()` - full emergent architecture space

### EMERGENT MUTATION OPERATORS (nas.emergent.operators)
8 operators for discovering unconventional architectures:
1. **EmergentLayerBirth** - Adds layers via geometric mean splitting
2. **EmergentLayerDeath** - Removes narrowest viable layers
3. **EmergentOperatorSwap** - Swaps activations (13+ operators: relu, tanh, sin, exp, etc.)
4. **EmergentLatentInteraction** - Multiplicative/gated latent structures
5. **EmergentArchitecturalCompression** - Sparsity-driven compression
6. **EmergentSINDyLibraryMutation** - Toggle basis function flags
7. **EmergentSkipConnection** - Mark skip connections in architecture
8. **EmergentOperatorLibrarySearch** - Composed operators (sin_exp, exp_sin, etc.)

### SEARCH AGENTS (nas.emergent.agent)
- **EmergentSearchAgent** - Agentic loop: propose → train → evaluate → analyze → mutate
- **EmergentEvolutionaryAgent** - Population-based with crossover/mutation
- **create_emergent_agent()** - Factory for instantiation

### LITERATURE INTEGRATION (nas.literature)
- **PaperReferralClient** - Simulated MCP endpoint, offline mode support
- **NASPaperIntegrator** - Orthogonal exploration at different search stages
- Research direction suggestions based on progress (early/mid/late stage)

### WORKFLOW TOOLS (nas.workflow)
- **GitWorkflow** - Automated branch creation, tagging, cherry-pick
- `hash_config()` - SHA256 config hashing
- `generate_experiment_name()` - Descriptive naming
- `format_experiment_branch()` - Parse experiment branches

### ANALYSIS TOOLS (nas.analysis)
- **ArchitectureComparator** - Pareto analysis, statistical summaries
- **MetricsDashboard** - Summary reports, markdown tables
- `export_comparison_results()` - JSON export for visualization

### BACKWARD COMPATIBILITY
All legacy imports continue to work:
```python
# Old style (still works)
from nas.search_algorithms import SearchSpace
from nas.agent import NASAgent
from nas.emergent_search import EmergentSearchAgent

# New modular style (recommended)
from nas.core import SearchSpace as CoreSearchSpace
from nas.execution import NASAgent as ExecutionNASAgent
from nas.emergent import EmergentSearchAgent, create_emergent_agent
```

### PACKAGING
- `setup.py` ready for pip install nas-sindy
- All subpackages auto-discovered via find_packages()
- Entry points for future CLI tools defined

---

## NAS Integration (Previous Work - 2026-03-10)

### Original Emergent Architecture Search Module

Created comprehensive NAS enhancement with emergent architecture discovery:

**New Files:**
- `nas/emergent_search.py` - Core emergent search algorithms with custom mutation operators
- `nas/tests/test_nas.py` - Comprehensive test suite for all NAS components
- `.claude/commands/analyze.md` - Model analysis and equation discovery skill
- `.claude/commands/emerge.md` - Emergent architecture search agent skill
- `.claude/commands/architect.md` - Architecture visualization and comparison skill

**New Skills Added:**
1. `/analyze` - Query experiments, extract SINDy coefficients, display discovered equations
2. `/emerge` - Agentic NAS with layer birth/death and operator mutations
3. `/architect` - Pareto frontier analysis, architecture diagrams, operator rankings
4. `/simplify` - Code review for NAS module patterns
5. `/test` - Comprehensive validation of NAS integration

**Key Classes:**
- `EmergentSearchAgent`: Wraps standard search with emergent mutations
- `create_emergent_agent()`: Factory for emergent agent instantiation

### Search Space Types
1. `sindy_basic` - Latent dim + poly order
2. `sindy_basic_continuous` - For Bayesian/evolutionary float search
3. `sindy_full` - Includes network widths, all activation flags
4. `classification_sindy` - With classification head parameters

### Database Schema
- experiments table: id, name, config_hash, base_config, architecture_config, metrics, status
- search_spaces table: hyperparameter definitions
- comparisons table: Pareto analysis results

---

## Project Overview
PyTorch implementation of SINDy (Sparse Identification of Nonlinear Dynamics) with autoencoders for discovering governing equations from trajectory data.

### Key Architecture Patterns
