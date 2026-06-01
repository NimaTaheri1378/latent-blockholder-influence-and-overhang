# Research Memory: Latent Blockholder Influence and Overhang

## Current Objective

Implement the full proposal-grade WRDS/EDGAR empirical pipeline, including BII/BOI signals,
econometric tests, ML/GPU modeling, backtests, visuals, dashboard, manifests, and public-safe
release preparation. Manuscript writing is out of scope.

## Guardrails

- Local operations only inside `F:\Github\Latent Blockholder Influence and Overhang`.
- Amarel operations only inside `/scratch/nt612/Github/Latent Blockholder Influence and Overhang`.
- Use Amarel main cluster `amarel.rutgers.edu`, not Newark.
- Use only allocation `55316108` on `cgpu-redhat/gpuc004`; stop if it is not visible.
- Never write API keys, WRDS credentials, server passwords, `.pgpass` contents, or EDGAR
  identity values to code, logs, manifests, commits, or chat summaries.
- Stop if WRDS/Rutgers auth requires a user phone push that is not accepted.

## Frontier

Repository scaffolding started on 2026-06-01. No data has been pulled yet.

