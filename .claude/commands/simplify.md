# /simplify - Code Review and Simplification

Review code for emergent architecture principles:
- Check for duplicate patterns in NAS module
- Identify architectural compression opportunities
- Dead code removal (unused search algorithms, configs)
- Sparsity-driven simplification suggestions

## Usage

```bash
/simplify --file <path_to_file_or_directory>
/simplify --nas-module
/simplify --check-duplicates
/simplify --dead-code
```

## Options

- `--file`: File or directory to analyze (required if not specifying --nas-module)
- `--nas-module`: Analyze entire nas/ directory for simplification opportunities
- `--check-duplicates`: Focus on finding duplicate code patterns
- `--dead-code`: Identify unused functions, imports, and variables
- `--suggest-references`: Provide references to similar patterns (CLERA comparison)

## Analysis Categories

### 1. Duplicate Pattern Detection
- Identifies repeated function implementations across files
- Flags redundant conditional logic
- Finds copy-paste code blocks (>80% similarity)

### 2. Architectural Compression Opportunities
- Identifies overly complex nested conditionals
- Suggests extracting reusable components
- Recommends abstraction for repetitive patterns

### 3. Dead Code Removal
- Unused function definitions
- Unreachable code branches
- Imports not used in the file or transitively

### 4. Sparsity-driven Simplification
- Identifies optional branches that could be removed if rarely triggered
- Flags configuration paths that may never be exercised

## Examples

### Analyze entire NAS module
```bash
/simplify --nas-module
```

### Check for duplicates in search algorithms
```bash
/simplify --file nas/search_algorithms.py --check-duplicates
```

### Find dead code with CLERA references
```bash
/simplify --file nas/agent.py --suggest-references
```

## Output Format

Reports are structured as:
```
=== FILE: <path> ===

[DUPES] Duplicate patterns found:
  - Line X-Y matches Line A-B (95% similar)
  - Pattern type: CONDITIONAL_CHAIN

[SUGGESTIONS] Architectural improvements:
  - Extract function for repeated logic at line X
  - Consider abstraction for pattern at lines X-Z

[DEAD_CODE] Potentially unused code:
  - Function 'unused_function' defined but never called
  - Import 'legacy_module' not used

```

## References

- Follows CLERA patterns from `../CLERA/`
- Compares with established SINDy implementation practices
- Uses heuristics for identifying simplification opportunities
