# 0.1.8 candidate validation

This directory records a local release candidate. Publication requires the
release owner's decision and the mandatory qualification results. All new
model support is experimental. The candidate retains the 0.1.8 support scope.

The GitHub release workflow takes `docs/qualification/release-0.1.8` as its
`evidence` input. Use `publish=false` for candidate testing. Use a dedicated, isolated
Apple Silicon runner with the label `mlx-one-hardware`, MLX Metal, and the
ten revision-pinned snapshots from `checkpoint-manifest.json` in its Hub cache.
The wheel tests resolve those files offline. Keep gated weights and credentials
on the authorized runner.

`validation.json` identifies the local artifacts and checkpoint runs.
`release-gate-summary.json` records the source hashes and pending gates.
`evidence-index.json` binds the machine-readable inputs, including the public file audit.
The package was built on `61c8fb9463`. The squash into `main` created
`4486a55b06`. All 756 package inputs are byte-identical at those commits.
The ancestry check uses the latter commit. The validation report retains the
original build and test IDs. Recheck the hashes after any runtime changes.

```bash
python scripts/release/validate.py --evidence docs/qualification/release-0.1.8
```

Candidate validation checks integrity. Publication additionally requires
`--publication`, all mandatory gates, owner approval and qualified checkpoints
in the versioned scope. Use the tested workflow artifacts for publication.

## GitHub Actions prerequisites

The candidate validation job verifies that the tested package commit is an
ancestor of the checkout. Set `fetch-depth: 0` on that job's checkout step
before running validation. Keep the source identity and gate checks enabled.
The checkpoint runs recorded here are from the installed candidate wheel.
Each worker still runs its own smoke tests against the frozen CI artifacts.
