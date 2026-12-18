# MPIE Architecture

MPIE (Manhwa Panel Intelligence Engine) is developed as a standalone project, separate from the manhwa-automation application.

## Initial objective

Build and evaluate a compact CPU-compatible vision system for:
1. Detecting panel boundaries and gutters.
2. Splitting long or composite pages into panel images.
3. Identifying partial-panel fragments and preserving reading order.
4. Protecting dialogue and artwork during later cleaning/localization stages.
5. Producing auditable results that account for every source image.

## Development principles

- Establish a deterministic image-processing baseline before training a neural model.
- Distinguish heuristic outputs from learned model predictions.
- Train only against documented labels; raw images alone are not supervised annotations.
- Keep datasets, checkpoints, and generated page images out of ordinary Git history.
- Track dataset versions, train/validation/test splits, model configuration, and evaluation metrics.
- Preserve original inputs and never overwrite source artwork.
- Evaluate on held-out pages and manually review failures.

## Compute constraints

The initial development target is CPU-only execution on a small VPS. Start with small models, low-resolution crops, batch sizes of 1–2, and strict thread limits. Do not assume a GPU is available.

## Storage policy

- GitHub: source code, tests, documentation, small configuration files.
- VPS: active datasets, training runs, checkpoints, and generated outputs.
- Separate backup storage: important datasets and model checkpoints.
- Never commit credentials, private source material, or large training artifacts.
