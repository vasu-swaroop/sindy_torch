# SINDy Torch Project

This is a PyTorch implementation for discovering governing equations using SINDy (Sparse Identification of Nonlinear Dynamics) combined with autoencoders.

## Project Goals
1. Start with simple ODEs and build better hyperparameter exploration schemes
2. Ablate over newer architectures like FSQ and compare with traditional autoencoders
3. Explore limitations of different dataset types and backbones
4. Validate on real-world biology, financial, and video datasets

## Architecture

### Core Model (SINDyAE)
- **Encoder**: MLP compressing input → latent space
- **Decoder**: MLP reconstructing from latent → input
- **SINDy**: Builds feature library from latent variables
- **Classification Head**: Optional class prediction from latent

### Loss Function
```
L = λ_recon * L_recon + λ_z * L_sindy_z + λ_x * L_sindy_x + λ_class * L_class + λ_reg * ||Ξ||_1 + L_ae_reg
```

Where:
- `L_recon`: Reconstruction loss (MSE)
- `L_sindy_z`: Latent dynamics loss
- `L_sindy_x`: Input space dynamics loss
- `L_class`: Classification loss (BCE)
- `||Ξ||_1`: SINDy coefficient regularization

## Key Files

| File | Purpose |
|------|---------|
| `models/autoencoder.py` | SINDyAE model definition |
| `models/schemas.py` | Configuration dataclasses |
| `losses/sindy_losses.py` | Loss functions |
| `train/training.py` | Training loop |
| `configs/config_utils.py` | YAML config loading |
| `src/core/loss_tracker.py` | Loss tracking/plotting |

## Reference Implementation
See `../CLERA/` for a well-tested reference implementation. Key patterns:
- Clean separation of configs and models
- YAML-based experiment configuration
- Transfer learning support
- GPU acceleration

## Code Style
- Use dataclasses for type-safe configs
- Prefer composition over inheritance
- Document complex mathematical operations
- Keep SINDy library construction explicit (order matters for inference)

## Running Experiments
```bash
python run_train.py --config configs/experiment.yaml
```

## Sequential Thresholding
1. Train with full SINDy regularization
2. Every `threshold_frequency` epochs, zero coefficients below `coefficient_threshold`
3. Continue until `max_active_terms` reached or epochs exhausted
4. Refinement phase: train without SINDy regularization

## Common Gotchas
- SINDy library order is fixed - must match during inference
- Jacobians computed via `vmap(jacrev(...))` - requires PyTorch 2.0+
- Loss weights are sensitive - start with CLERA defaults

---

# Autoresearch Program Instructions

This project supports an **autoresearch** experiment mode for autonomous model discovery through iterative experimentation.

## Setup

To set up a new autoresearch experiment:

1. **Agree on a run tag**: Propose a tag based on today's date (e.g., `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good before starting.

## Experimentation Protocol

Each experiment runs on a single GPU with a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). Launch experiments simply as: `uv run train.py`.

### What You CAN Do
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

### What You CANNOT Do
- Modify `prepare.py`. It is read-only. Contains fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. Only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

### Goal
Get the **lowest val_bpb** (bits per byte). Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size.

### VRAM
A soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

### Simplicity Criterion
All else being equal, **simpler is better**. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change:
- Weigh the complexity cost against the improvement magnitude
- A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it.
- A 0.001 val_bpb improvement from deleting code? Definitely keep.
- An improvement of ~0 but much simpler code? Keep.

### First Run
Your very first run should always be to **establish the baseline**, so you will run the training script as-is.

## Output Format

When the script finishes, it prints a summary:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Extract the key metric from the log file:
```
grep "^val_bpb:" run.log
```

## Logging Results

Log each experiment to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

TSV format with header and 5 columns:
```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g., 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g., 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:
```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The Experiment Loop

Experiments run on a dedicated branch (e.g., `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

**LOOP FOREVER:**

1. Look at the git state: current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment:
- If it's something dumb and easy to fix (e.g., a typo, a missing import), fix it and re-run.
- If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!