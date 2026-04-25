# MNIST Anomaly Detection with Autoencoder

Anomaly detection on MNIST using a fully-connected autoencoder trained exclusively
on normal digits. The model uses per-sample reconstruction error as the anomaly score:
digits it was not trained on reconstruct poorly, producing higher errors that flag them
as anomalies.

Digit 4 is the anomaly class. Digit 8 is reserved for hyperparameter tuning (dev set)
and never used during training. Digit 4 is touched exactly once, during final evaluation.

## Structure

```
anomaly-detection-ae/
├── data/
│   └── MNIST.npz               # Dataset (see Data section below)
├── docs/
│   └── references.bib          # BibTeX references for the report
├── report/                     # Report source and compiled PDF (not tracked)
├── results/
│   ├── figures/                # All experiment plots
│   ├── models/
│   │   └── final_model.pth     # Saved weights of the best configuration
│   └── metrics.json            # Experiment AUC values and final evaluation metrics
└── src/
    └── main.ipynb              # Main notebook
```

## Setup

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended but not required. The notebook detects the device
automatically and falls back to CPU.

## Running

Open `src/main.ipynb` and run all cells in order. The notebook trains all models,
runs the experiments, and saves figures, the final model, and metrics to `results/`.

Sections 7-9 can be run without repeating the experiments by loading the saved model:

```python
final_model = AutoEncoder(
    dimensions=(28, 28),
    hidden_size_encoder=(512, 128),
    hidden_size_decoder=(128, 512),
    nz=8
)
final_model.load_state_dict(torch.load('../results/models/final_model.pth'))
final_model.to(device).eval()
```

## Data

`data/MNIST.npz` is a course-specific version of MNIST. It differs from standard
sources: pixel values are already normalized to [0, 1] as float32, and labels are
one-hot encoded. Using a standard MNIST file will break the pipeline silently.

## Report

The report is written in Typst. To compile it to PDF:

```bash
typst compile report/report.typ
```

Typst can be installed from [typst.app](https://typst.app) or via a package manager
(`winget install Typst.Typst` on Windows, `brew install typst` on macOS). The
bibliography file is at `docs/references.bib`.

## Experiments

| Experiment | Finding |
|---|---|
| nz sweep | Best at `nz=8`, AUC = 0.9477 on dev set |
| hidden_size sweep | Best at `(512, 128)`, AUC = 0.9638 on dev set |
| PCA baseline | Best PCA AUC = 0.8165; AE outperforms by 0.147 |
| t-SNE | Digit 4 forms a distinct cluster; false negatives resemble digit 9 |

**Final evaluation on test/4:** AUC = 0.9317, Recall = 0.8625, F1 = 0.5780.