# Refactor to Match CLERA Pattern

Refactor a file in sindy_torch to match the CLERA implementation pattern while preserving current functionality.

## Steps

1. Identify the file to refactor
2. Read the CLERA reference implementation
3. Check for any custom functionality in sindy_torch that should be preserved
4. Apply CLERA patterns:
   - Dataclass configs
   - Clean module structure
   - Consistent naming conventions
   - Type hints
5. Verify imports and dependencies
6. Test that the refactored code works

## Files to Consider for Refactoring

- `models/autoencoder.py` - Match SINDyAE structure
- `models/schemas.py` - Consolidate dataclasses
- `losses/sindy_losses.py` - Match loss computation
- `train/training.py` - Match training loop pattern
- `configs/config_utils.py` - YAML loading pattern