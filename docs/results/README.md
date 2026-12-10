# Recorded experimental results

These JSON files were copied from the project's supplied `artifacts.rar`. All recorded values are preserved; Git normalizes text line endings. They preserve existing validation/test metrics and training histories. No models were retrained during repository preparation.

- `disease_baseline/`, `disease_efficientnet/`, and `disease_mobilenet/` contain validation metrics and training histories.
- `disease_ensemble.validation.json` records the selected disease ensemble's validation metrics.
- `nutrient/` contains validation metrics, test metrics, and training history.
- `irrigation/` contains validation and test metrics.
- `pest/` contains detection validation metrics.
- `weather/` contains validation model selection and held-out test errors.

Disease and pest test reports were not present in the supplied records. Do not describe their validation scores as independent test performance. Model checkpoints, inference metadata, and datasets remain outside Git; restore the original artifact archive under `artifacts/` to run the trained models.
