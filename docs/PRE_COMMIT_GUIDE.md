# Pre-commit Hooks Guide

This project uses [pre-commit](https://pre-commit.com/) to ensure code quality and consistency before commits.

## What Are Pre-commit Hooks?

Pre-commit hooks are scripts that run automatically before each `git commit`. They:

- Check code for common issues
- Format code automatically
- Run linting and type checking
- Prevent committing problematic code

## Installation

```bash
# Install pre-commit hooks
make precommit

# OR manually
pre-commit install
```

## Configured Hooks

### 1. Standard Checks

- **trailing-whitespace**: Remove trailing whitespace
- **end-of-file-fixer**: Ensure files end with newline
- **check-yaml**: Validate YAML syntax
- **check-json**: Validate JSON syntax
- **check-added-large-files**: Prevent committing large files (>10MB)
- **debug-statements**: Detect Python debugger imports

### 2. Code Formatting

- **black**: Python code formatter (line length: 100)
- **isort**: Sort Python imports (compatible with black)

### 3. Linting

- **flake8**: Python style guide enforcement
- **mypy**: Static type checking for Python

### 4. Documentation

- **pydocstyle**: Check docstring conventions (NumPy style)

### 5. Security

- **bandit**: Find common security issues in Python code

### 6. Markdown

- **markdownlint**: Lint and fix Markdown files

## Usage

### Automatic (Recommended)

Once installed, hooks run automatically on `git commit`:

```bash
git add src/models/location_model.py
git commit -m "Add new feature"

# Pre-commit hooks will run automatically
# If any fail, the commit is blocked
# Fix the issues and commit again
```

### Manual Execution

Run hooks without committing:

```bash
# Run on all files
pre-commit run --all-files

# Run on staged files only
pre-commit run

# Run specific hook
pre-commit run black --all-files
pre-commit run flake8 --all-files
```

### Using Make Commands

```bash
# Format code (black + isort)
make format

# Run linting (flake8 + mypy)
make lint
```

## Common Scenarios

### Scenario 1: First Time Running Hooks

```bash
$ git commit -m "Initial commit"

[INFO] Initializing environment for https://github.com/psf/black.
[INFO] Installing environment for https://github.com/psf/black.
[INFO] Once installed this environment will be reused.
[INFO] This may take a few minutes...

# Hooks are cached after first run
# Subsequent commits are fast
```

### Scenario 2: Hook Fails

```bash
$ git commit -m "Add feature"

black....................................................................Failed
- hook id: black
- files were modified by this hook

reformatted src/models/new_feature.py

# Fix applied automatically by black
# Re-stage and commit
$ git add src/models/new_feature.py
$ git commit -m "Add feature"
```

### Scenario 3: Skip Hooks (Emergency)

```bash
# Skip all hooks (use sparingly!)
git commit --no-verify -m "Emergency fix"

# Or set environment variable
SKIP=black git commit -m "Skip only black"
```

## Configuration

### Project Configuration: `.pre-commit-config.yaml`

```yaml
repos:
  - repo: https://github.com/psf/black
    rev: 23.12.1
    hooks:
      - id: black
        args: ['--line-length=100']
```

### Python Tools: `pyproject.toml`

```toml
[tool.black]
line-length = 100
target-version = ['py39']

[tool.isort]
profile = "black"
line_length = 100
```

## Updating Hooks

Pre-commit can automatically update hook versions:

```bash
# Update to latest versions
pre-commit autoupdate

# Review changes in .pre-commit-config.yaml
# Commit the updated file
git add .pre-commit-config.yaml
git commit -m "Update pre-commit hooks"
```

## Troubleshooting

### Hooks Too Slow?

```bash
# Run only fast hooks
SKIP=mypy git commit -m "Fast commit"

# Or disable specific hooks in .pre-commit-config.yaml
```

### Installation Issues?

```bash
# Reinstall hooks
pre-commit uninstall
pre-commit clean
pre-commit install

# Clear cache
pre-commit clean
```

### Conflicts with IDE?

Configure your IDE to use the same settings:

- **Black**: Set line length to 100
- **isort**: Use "black" profile
- **flake8**: Ignore E203, W503

## CI Integration

Hooks also run in CI (if configured):

```yaml
# .github/workflows/pre-commit.yml
- uses: pre-commit/action@v3.0.0
  with:
    extra_args: --all-files
```

## Best Practices

1. **Install hooks early**: Run `make precommit` immediately after cloning
2. **Run manually first**: Test with `pre-commit run --all-files` before committing
3. **Format before committing**: Use `make format` to fix issues proactively
4. **Don't skip hooks**: They exist for good reasons
5. **Update regularly**: Run `pre-commit autoupdate` monthly

## Excluded Directories

The following are excluded from hooks:

- `data/` - Data files
- `models/` - Saved model weights
- `reports/` - Generated reports
- `notebooks/` - Jupyter/Marimo notebooks (partially)
- `*.egg-info/` - Package metadata

## Custom Hooks

To add custom hooks, edit `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: local
    hooks:
      - id: custom-check
        name: Custom Check
        entry: python scripts/custom_check.py
        language: python
        files: \.py$
```

## Getting Help

- **Documentation**: <https://pre-commit.com/>
- **Hook repository**: <https://github.com/pre-commit/pre-commit-hooks>
- **Black docs**: <https://black.readthedocs.io/>
- **Flake8 docs**: <https://flake8.pycqa.org/>

## Summary

Pre-commit hooks help maintain code quality automatically. Once set up, they:

- ✅ Catch issues before code review
- ✅ Enforce consistent style across team
- ✅ Reduce manual code review overhead
- ✅ Prevent broken commits

**Quick start**: `make precommit` → commit as usual → hooks run automatically! 🎉
