# Mathematical Reasoning Verification | Big Data Analytics

Three-class process supervision on OpenAI PRM800K: incorrect (−1), neutral (0), correct (+1). This repository preserves the original experiments and a revised implementation of all nine required architectures, with PCA as the Big Data algorithm.

## Results at a glance

The earlier Colab run (6,000 train / 1,000 validation / 1,500 test, as reported in its summary) achieved 36.83% macro F1 with logistic regression. PCA reduced 2,000 features to 64 (96.8%), retaining 50.89% explained variance. The revised notebook has no recorded outputs; its results are not yet verified. Decision Tree in the earlier run is not LightGBM.

![Earlier Colab macro F1](results/colab_v1/macro_f1_comparison.png)

## Repository map

- `notebooks/PRM800K_Final.ipynb`: revised primary implementation, as supplied.
- `notebooks/archive/`: original fast-track and executed early notebook.
- `src/train.py`: Python export of the revised notebook; `src/pilot.py`: original pilot.
- `results/`: separate historical runs and destination instructions for revised results.
- `docs/`: final report and methodology notes.
- `presentation/`: earlier results presentation, not a revised-run presentation.
- `data/`: dataset acquisition and upstream documentation.

## Run in Google Colab

1. Enable a GPU runtime and upload `notebooks/PRM800K_Final.ipynb`.
2. Download the original PRM800K archive containing the four JSONL files (see [data instructions](data/README.md)); upload as `/content/prm800k-main.zip`.
3. Run all cells. Setup installs Java 17, Spark 3.5.3 and attempts SynapseML 1.0.4. Maven access is required for SynapseML.
4. Download `/content/results_v2.zip` after completion. Keep the actual backend recorded in `settings.json`.

The full configuration caps train/validation/test at 30,000/3,000/10,000, with eight epochs and 256 tokens. Runtime depends on hardware. The supplied script is Colab-oriented and installs system packages; do not run it on a local machine without reviewing setup. A smoke configuration (`SMOKE=1`) requires dependencies installed in advance and deliberately skips SynapseML; it is not a compliance run.

## Models and evaluation

Logistic regression, random forest, one-vs-rest gradient boosting, LightGBM, bidirectional LSTM, CNN, encoder-only, causal decoder-only and encoder-decoder transformers. Neural models are trained from scratch. Metrics: accuracy, macro precision/recall/F1, incorrect-class precision/recall, confusion matrices and timing. The revised run uses class weights and fits feature transformations on training data.

## Reproducibility caveats

The revised code pools official train/test files before a seeded problem-level 70/12/18 split; this is a custom benchmark, not the official held-out evaluation. Duplicate labels are resolved by last occurrence, not consensus. The LightGBM fallback runs a single Python training task in Spark and is not distributed SynapseML training. The revised notebook has been syntax-checked, not executed here. See [methodology](docs/README.md).

## Citation

Lightman et al. (2023), *Let's Verify Step by Step*, arXiv:2305.20050. [Paper](https://arxiv.org/abs/2305.20050) · [Dataset](https://github.com/openai/prm800k). Dataset rights remain with upstream; no new project license is asserted.
