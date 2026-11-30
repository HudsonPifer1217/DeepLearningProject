# Lead I or Twelve?

How much of the ability to tell normal from abnormal ECGs survives when a model sees 12 leads, the 6 limb leads, or Lead I alone (the smartwatch lead)? Built on PTB-XL 1.0.3.

## Run on Colab

Open a notebook and choose **Runtime → Run all**. The first cell clones this repo and installs what's missing, so nothing has to be uploaded.

| Notebook | What it does | Colab |
|---|---|---|
| `Checkpoint1_PTBXL.ipynb` | Downloads PTB-XL (about 6 minutes), builds labels, lead sets and features | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/Checkpoint1_PTBXL.ipynb) |
| `02_baselines.ipynb` | Preprocessing, split, logistic regression and gradient-boosted trees | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/02_baselines.ipynb) |
| `03_evaluation.ipynb` | Test-set results for the baselines, with confidence intervals | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/03_evaluation.ipynb) |
| `04_cnn.ipynb` | The 1D ResNet: model, tuning, training curves, cross-validated results | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/04_cnn.ipynb) |
| `05_results.ipynb` | Final test-set results table and headline figures (all models) | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/05_results.ipynb) |
| `06_noise.ipynb` | Lead-I CNN on test recordings with added real-world noise | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/06_noise.ipynb) |
| `07_error_analysis.ipynb` | Which diagnoses are lost with fewer leads, and the errors every model makes | [open](https://colab.research.google.com/github/HudsonPifer1217/DeepLearningProject/blob/main/07_error_analysis.ipynb) |

Only `04` and `06` need `Checkpoint1` to run first (they read the raw waveforms). The others run on their own: the feature table, the split, every model's predictions and the 15 trained CNN fold models are committed in `data/`, `results/` and `models/`. Retraining the CNN from scratch (`python train_cnn.py all`) takes about 3 hours on a laptop CPU.

## Run locally

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
```

Running `Checkpoint1_PTBXL.ipynb` once downloads the raw data to `data/ptb-xl/`. `pytest test_evaluate.py` checks the evaluation code.

See `PROJECT_PLAN.md` for the plan, `DECISIONS.md` for why things are the way they are.
