# IDPInterp

Sparse-autoencoder interpretability of how protein language models (PLMs) represent intrinsic disorder, and how the training objective shapes that representation.

This is the code and feature atlas for the paper *Training objective shapes how protein
language models represent intrinsic disorder* (MLCB 2026). We train TopK sparse
autoencoders (SAEs) with an auxiliary loss on two PLMs with contrasting objectives —
ESM-2 (evolutionary covariation) and SeqDance (biophysical dynamics) — evaluate the
resulting features against residue-level disorder annotations with a region-aware F1, and
describe each feature with a language model, validated by held-out activation prediction.

ESM-2 represents disorder as a compositional basis of ~45 monosemantic
feature families and does not resolve conformational sub-states; SeqDance additionally
encodes hydrophobic collapse (the signature of the molten globule) in a feature with no
counterpart in ESM-2.

## Repository layout

```
idpinterp/            SAE architectures, trainer, region-aware evaluator, embedders, data utils
scripts/              Numbered pipeline stages (01–13) plus make_figures.py
conf/                 Hydra configs (model/, sae/, dataset/, paths, ...)
tests/                Unit tests
outputs/              Curated result snapshot (see "Feature atlas" and "Figures" below)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .          # or: pip install -r requirements.txt
```

Requires Python ≥ 3.9. Training uses a CUDA GPU; the analysis and figure scripts run on CPU.

## Feature atlas (the released resource)

The interpreted atlases live under `outputs/atlas/`, one directory per model:

- `esm2_8m_topk_32x_k64_layer4/`
- `seqdance_topk_32x_k64_layer10/`

Each `atlas_table.csv` has one row per evaluated feature with columns:

| column | meaning |
|---|---|
| `feature_idx` | SAE feature index |
| `triplet` | best-matching disorder axis (MobiDB/DisProt annotation) |
| `f1`, `precision`, `region_recall` | region-aware scores on the held-out test split |
| `best_threshold` | activation threshold selected on validation |
| `average_precision` | threshold-free precision |
| `description` | language-model description of the driving sequence property |
| `pearson_r` | held-out validation of the description (predicted vs. measured activation) |
| `family` | decoder-clustering family assignment |

`feature_descriptions.csv` is the human-readable description table; `atlas_summary.json`
holds per-model aggregate statistics (feature counts by F1, family count, median r).

## Running the full pipeline

The pipeline is a sequence of Hydra scripts; representative invocations:

```bash
python scripts/01_fetch_mobidb.py                       # fetch/annotate the disorder corpus
python scripts/02_generate_embeddings.py model=esm2_8m  # per-residue PLM embeddings
python scripts/03_train_sae.py     model=esm2_8m sae=topk_32x
python scripts/04_evaluate_atlas.py model=esm2_8m sae=topk_32x   # region-aware F1 (val->test)
python scripts/05_describe_features.py                  # automated descriptions + validation
python scripts/11_compare_models.py                     # cross-model activation correlation, CKA
python scripts/12_bootstrap_ci.py                       # paired region-level bootstrap
```

Swap `model=seqdance` to run the dynamics-trained model. Configuration options (SAE
hyperparameters, layers, dataset, `paths=colab` for Colab + Drive) are documented in
`DEVELOPER_GUIDE.md`.

### External dependencies and keys

- SeqDance weights/code are obtained from the public SeqDance repository; point the
  embedder at your local clone with `export SEQDANCE_REPO=/path/to/SeqDance`.
- Automated interpretation reads an API key from the environment:
  `ANTHROPIC_API_KEY` (preferred) or `GEMINI_API_KEY`. 

## Data sources

Residue- and region-level disorder annotations are from **DisProt** and **MobiDB**;
protein sequences are from **UniProt/Swiss-Prot**. The SAEs are trained without disorder
labels.

## License

Released under the MIT License.
