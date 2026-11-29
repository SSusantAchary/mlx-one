# Security policy

## Reporting a vulnerability

Do not open a public issue for a security problem. Report it privately through
GitHub's vulnerability reporting:

https://github.com/SSusantAchary/mlx-one/security/advisories/new

Include:

- the affected MLX-One version and commit,
- the operating system and Apple Silicon hardware,
- a minimal reproduction,
- relevant logs with API keys, tokens and local paths removed.

The maintainer will acknowledge the report, assess impact, and coordinate a fix
and disclosure. Please allow time for a patched release before public
disclosure.

## Scope

MLX-One runs local model inference. Reports about the Python package, CLI,
HTTP/SSE server, bundled Web UI, checkpoint loading, and release artifacts are
in scope. Model weights and third-party checkpoints retain their own licenses
and security terms.
