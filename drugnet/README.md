# DrugNet: drug discovery using neural networks

An end-to-end early-stage screening pipeline that follows the project synopsis:

```
Data collection -> Preprocessing -> Molecular representation -> Model training -> Validation -> Deployment & ranking
```

| Synopsis item | Where it lives |
|---|---|
| Data: ChEMBL bioactivity, Tox21 toxicity | `data/chembl/*_clean.csv`, `data/tox21/`, `src/data.py` |
| Representations: fingerprints, graphs, SMILES | `src/features.py` (ECFP4, 33-feature atom graph, SMILES tokens) |
| Models: DNN, GCN, RNN (+ random-forest baseline) | `src/models.py` |
| Training and validation (ROC-AUC, accuracy, RMSE) | `src/train.py` |
| Screening and ranking | `src/inference.py` |
| Web interface | `app/streamlit_app.py` |

## What makes it more than a standard "train three networks" project

* **Honest validation.** Every model is evaluated on a random split *and* a Bemis-Murcko scaffold split
  (and optionally a temporal split for ChEMBL). The code asserts that train/test share no scaffold.
* **A strong baseline.** Random forest on ECFP4 is included because it is hard to beat.
* **Class imbalance** is handled with weighted losses; PR-AUC and top-10% hit rate are reported next to ROC-AUC and accuracy.
* **Applicability domain.** The app shows how similar each candidate is to the training actives, so low-confidence predictions are visible.
* **Multi-property ranking.** Bioactivity model + Tox21 toxicity model give a combined score
  `P(active) x (1 - toxicity risk)`, a transparent heuristic, not a validated safety model.

## Setup (Windows / macOS / Linux, Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

GPU (optional, strongly recommended for the GCN and GRU): install a CUDA build of PyTorch first.
For RTX 50-series cards you need CUDA 12.8 or newer:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

The code uses the GPU automatically if PyTorch can see it, otherwise the CPU.

## Run

```bash
# 1. Train and benchmark (writes results/*.csv, results/*.png, models/*)
python -m src.train --dataset EGFR                    # all four models, random + scaffold splits
python -m src.train --dataset ABL1 --splits random scaffold temporal --seeds 3
python -m src.train --dataset CDK2 --task regression  # pChEMBL regression, reports RMSE
python -m src.train --dataset JAK1 --fast             # 12 epochs, quick demo

# 2. Full Tox21 (the repo ships only a 500-molecule sample for testing)
python -m src.download_tox21                          # or place tox21.csv.gz in data/tox21/
python -m src.train --dataset TOX21 --splits random scaffold

# 3. Web app
streamlit run app/streamlit_app.py
```

Datasets bundled: ABL1, CDK2, EGFR, JAK1 (ChEMBL, IC50, active = pChEMBL >= 6.5).
To add another target, put `<NAME>_clean.csv` in `data/chembl/` with columns
`std_smiles, pchembl, year, n_measurements, active`.

## Output files

* `results/<DATASET>_<task>_metrics.csv`: every model, split and seed
* `results/<DATASET>_<task>_generalization_gap.png`: random vs scaffold performance
* `results/<DATASET>_classification_roc.png`: ROC curves on the scaffold test set
* `models/`: trained weights, metadata and the reference set used for the applicability-domain check

## Honest limits (say these in your presentation)

* The pretrained models in `models/` were trained quickly (few epochs, CPU). Retrain on your machine for final numbers.
* The bundled Tox21 file is a 500-molecule sample for testing the pipeline. Do not quote its numbers; download the full set.
* Scaffold and temporal results are lower than random-split results. That is expected, and it is the point of reporting them.
* "Active" means pChEMBL >= 6.5 from heterogeneous literature assays. Predictions prioritise compounds for experiments; they do not replace them.
* ZINC15 (named in the synopsis) has no activity labels, so it is not a training source. It can serve as a library of candidates to screen: export SMILES and upload them in the app.

## Data provenance

ChEMBL bioactivity records (IC50, binding assays) were cleaned (largest fragment, neutralised, canonical SMILES; median pChEMBL per molecule; earliest publication year). Tox21 sample taken from the Chemprop test data (MIT licence).
