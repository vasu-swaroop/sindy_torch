# Emergent Architecture Search: SINDyAE

## Motivation
**Goal:** Discover emergent **Rule-34-like architectures** through NAS, moving beyond fixed templates.

Traditional NAS typically searches over **constrained discrete hyperparameters** (e.g., $latent\_dim \in \{4,8,16\}$, $poly\_order \in \{1,2\}$). This effectively restricts discovery to **pre-imagined architectures** and known inductive biases.

This work aims to create an **agentic Neural Architecture Search (NAS) system** that explores **orthogonal, unconventional, and even pathological neural structures**, allowing the system to discover **entirely new neural architectures and functional operators**.

Instead of tuning networks, the system should **invent networks**.

---

## Current Limitations
Current NAS frameworks explore a **narrow hyperparameter grid**:
- **Latent Dimensions:** Fixed sizes or small sets.
- **Learning Rates:** Optimized rather than evolved.
- **Polynomial Order:** Discrete integer selections.
- **Templates:** Fixed encoder/decoder structures.

This results in **architecture optimization**, not **architecture discovery**. To achieve emergence, the search must include:
- **Topology:** Non-sequential connectivity.
- **Computation Graphs:** Arbitrary operator nodes.
- **Nonlinear Operator Libraries:** Evolving activation sets.
- **Information Flow Structures:** Skip connections and gated paths.
- **Symbolic Operations:** Direct integration of mathematical primitives.

---

## Proposed Approach: Orthogonal Architecture Exploration
The architecture search must move from **parameter tuning** to **open-ended structural exploration** across multiple orthogonal dimensions:
- Topology & Connectivity
- Function Composition
- Operator Algebra
- Information Flow Dynamics
- Representation Structure

---

## 1. Continuous Architecture Parameterization
Instead of fixed discrete hyperparameters, treat architecture parameters as **continuous variables** that are discretized during instantiation to create a smooth architecture manifold.

```python
# Discretization logic
latent_dim = int(round(search_param["latent_dim"]))
ae_widths = [int(round(w)) for w in search_param["widths"]]
num_layers = int(round(search_param["depth"]))
```

**Search Ranges:**
- $latent\_dim \in [2, 64]$
- $layer\_width \in [8, 2048]$
- $num\_layers \in [0, 10]$

## 2. Layer Birth and Death
Allow architectures to dynamically grow or shrink during the search process.

**Possible Mutations:**
- **Add/Remove Layer:** Change network depth.
- **Split/Merge Layer:** Redistribute weights or capacity.
- **Insert Functional Block:** Adding nonlinear transformation modules.

**Example Evolution:**
- `Input → 256 → 64 → Latent`
- *becomes*
- `Input → 256 → 128 → 64 → Latent`
- *or*
- `Input → 256 → [Skip] → Latent`

Architectures should self-simplify under sparsity pressure to maintain computational efficiency.

## 3. Computational Graph NAS
Instead of sequential layers, search over arbitrary computation graphs.

**Nodes Represent:**
- **Linear/Conv:** Standard transformations.
- **Arithmetic:** Multiplication, division, addition.
- **Functional:** Activation (ReLU, Tanh) or symbolic (Sin, Exp).
- **Control:** Gated units or attention mechanisms.

**Edges Represent:** Data flow and residual connectivity.

**Example Graph Segment:**
```python
z1 = Linear(x)
z2 = sin(z1)
z3 = z1 * z2
z4 = exp(z3)
```
This enables the discovery of new computational motifs beyond traditional MLP/CNN structures.

## 4. Operator-Level Neural Discovery
Instead of fixed activation functions, allow the network to search over an extensible operator library.

**Candidate Operators:**
- `relu`, `tanh`, `sigmoid`
- `sin`, `cos`, `exp`, `log`
- `reciprocal`, `square`, `cube`
- `learned polynomial`
- `gated operator`

**Composition Rules:**
Operators can be **stacked**, **composed**, **parameterized**, or **evolved**.
- *Example Emergent Transform:* $f(x) = \sin(\exp(x)) + x^3$

The system should "invent" nonlinear transformations specifically useful for the target dynamics.

## 5. Exotic Latent Interaction Structures
Explore non-standard latent spaces to reveal hidden dynamical representations.

**Interaction Types:**
- **Multiplicative Latents:** $z_3 = z_1 \odot z_2$
- **Gated Latents:** $z_3 = z_1 \odot \sigma(z_2)$
- **Dynamical Couplings:** $\frac{dz_1}{dt} = z_1 \cdot z_2$
- **Attention-Style Routing:** $z_{out} = \text{softmax}(Wz) \odot z$

## 6. Emergent SINDy Library Discovery
Instead of manually defining SINDy libraries, allow the system to search over symbolic function sets.

**Supported Operators:**
- Polynomial, Trignometric (Sine/Cosine), Exponential.
- Rational Functions & Reciprocals.
- Learned Basis Functions.

**Search Parameters:**
- `poly_order` $\in [1, 5]$
- `operator_subset` $\in$ Power set of operators.
- `sparsity_threshold` for feature selection.

## 7. Evolutionary Architecture Search
Use genetic algorithms to explore unconventional architectures.

### Process Phases:
1. **Initialization:** Start with a population of baseline AE architectures.
2. **Mutation:**
   - Add/remove layers or nodes.
   - Change layer widths or connectivity.
   - Swap operator types in computation nodes.
3. **Crossover:** Combine components from successful parents:
   - `Encoder_A` + `Decoder_B`
   - `Library_A` + `Architecture_B`
4. **Selection (Fitness Function):**
   $$Fitness = Reconstruction\_Loss + SINDy\_Error + \lambda_1 \cdot Sparsity + \lambda_2 \cdot Complexity$$

Architectures that achieve minimal complexity with maximal accuracy survive.

## 8. Orthogonal Architecture Experiments
Encourage exploration of unusual architectural regimes to define boundaries.

**Experimental Scenarios:**
- **Ultra-Thin Networks:** High compression (e.g., $2000 \to 3 \to 2000$).
- **Extreme Depth:** $2000 \to 512 \to 256 \to 128 \to 64 \to 32 \to 16 \to 8 \to 6$.
- **Wide Bottlenecks:** Inverse compression ($2000 \to 1024 \to 2048 \to 6$).
- **Asymmetric Structures:** Simple Encoder ($2000 \to 64 \to 6$) with Complex Decoder.
- **Operator-Heavy Paths:** `Linear → Sin → Multiply → Exp → Tanh → Latent`.
- **Random Symbolic Blocks:** $z = \log(\exp(x) + x^2)$.

## 9. Agentic Architecture Search
Use an agentic loop to analyze experiment outcomes and propose mutations.

**Agent Cycle:**
1. **Propose:** Design architecture based on previous failures.
2. **Train:** Execute training run.
3. **Evaluate:** Extract metrics (Stability, Accuracy, Sparsity).
4. **Analyze:** Identify bottlenecks or unused capacity.
5. **Mutate:** Apply structural changes.

**Optimization Goals:**
- Reduce unnecessary depth.
- Prune unused operator nodes.
- Compress the latent manifold.
- Simplify discovered governing equations.

## 10. Emergence Metrics
Track signals indicating successful architecture discovery.

- **Minimal Latent Dimension:** Smallest space preserving full dynamics.
- **Sparsest Governing Equations:** Fewest SINDy terms for explanation.
- **Architectural Compression:** Efficiency (Performance / Parameters).
- **Operator Dominance:** Unexpected operators becoming critical nodes.
- **Topology Novelty:** Unseen computational motifs (e.g., recursive paths).

---

## Expected Outcomes
The system should be capable of discovering:
- **Novel Autoencoder Topologies:** Non-standard connectivity.
- **Unconventional Computational Graphs:** Beyond MLP/CNN patterns.
- **Minimal Latent Representations:** For complex biological dynamics.
- **Sparse Governing Equations:** Interpretable models via SINDy.
- **New Nonlinear Compositions:** Invented activation functions.

The end goal is an **open-ended architecture discovery engine** capable of producing previously unseen neural network structures and dynamical representations.