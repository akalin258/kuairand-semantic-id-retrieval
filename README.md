# Do Semantic Video IDs Improve Generative Retrieval?

This is the experiment companion to the CSC5051 Track B report. On KuaiRand-Pure, grouping by first tag changes the primary HR@10 by +0.112 percentage points (paired user 95% interval −0.051 to +0.288). Recall@100 improves by 1.288 points. The 1K timing study has too few hits to establish equivalent quality.

## Verify the main table in one command

Use Python 3.12 with NumPy 2.4.4. Run the following from this directory.

```sh
python replay.py
```

This offline path uses ranks.npz. Each array stores a target's rank through position 100 in a common row order. The value 101 means outside the top 100. The script computes all 18 metrics and resamples the same users jointly across three pairs for each cutoff. It checks the table against means.csv, then reads the archived timing and beam logs. See verified.txt for the independent run from the supplied Pure weights.

## Replay every prediction from the original data

The authors of [KuaiRand](https://kuairand.com/) release [KuaiRand-Pure](https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz) and [KuaiRand-1K](https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz). Cite Gao et al., CIKM 2022, [DOI](https://doi.org/10.1145/3511808.3557624). The [dataset README](https://github.com/chongminggao/KuaiRand) lists CC BY-SA 4.0. Derived rank and evaluation data here retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They summarize model outputs for this study. No raw logs or account IDs are bundled.

Install the dependencies listed in requirements.txt in your chosen environment. For the original Pure replay use Windows, Python 3.12.12, PyTorch 2.11.0+cu128 (CUDA 12.8), RTX 3050 Ti Laptop and the pinned libraries. Extract Pure under data/raw/KuaiRand-Pure/data, or pass the directory containing its five relevant CSV files directly to prepare_pure.py. Run these commands.

```sh
python prepare_pure.py
python replay.py --predict
```

The first command runs the preprocessing cells used by the project and checks the shapes and SHA-256 hashes of the train, validation and test arrays. The frozen input pipeline also checks Parquet bytes, so use the pinned versions. The second command validates checkpoint hashes, predicts on the entire test split and reports any change in capped target ranks. Stable descending sort breaks score ties by video ID. GPU kernels, package versions and precision may change near-ties. A CPU fallback exists but is slower. The two steps above were checked with the official Pure files and the original hardware. The replay uses nine trained models and one popularity baseline. The output ranks matched across 178,000 user–run pairs.

## Rebuild the analysis figures

```sh
python plots.py
```

This uses Matplotlib, NumPy, the archived logs, ranks and the case-47 group membership mask. Figure 1 is vector artwork embedded in the separate report source. Figures 2–4 are written to figures/. The full loss decomposition is in logs/likelihood.csv. The uncertainty bands in the cutoff chart are ranges across seeds. They are distinct from the bootstrap intervals reported in the text.

## Retrain Pure if needed

The archived training implementation runs on a CUDA GPU. After preprocessing, run the following with a fresh output folder. The first command prints the new run directory. Substitute that path for RUN_DIR in the next two commands.

```sh
python snapshot/source/run_pure.py --full
python snapshot/source/summarize_pure.py RUN_DIR
python snapshot/source/diagnose_pure.py RUN_DIR
```

Report the resulting analysis/test_std/means.csv and primary.json, not the stored ranks, when evaluating a new training run. The supplementary MLP and ranking tasks in the training script are outside the primary table. The first-tag and shuffled codebooks share per-group sizes. The test statistic was fixed in experiments/preflight_20261215/设计.md. The accompanying audit did not repeat training.

## Scale study

The values in logs/scaling_pool/metrics.jsonl come from synchronized passes over nested candidate pools with fixed seed-2026 weights. Use the test_std split. The original full-size 1K checkpoint files were not available for distribution. To run a new benchmark, extract the 1K data under data/raw/KuaiRand-1K/data. Use a separate Linux GPU environment matching Python 3.12.3, NumPy 2.4.6, PyTorch 2.12.1+cu130, CUDA 13.0, RTX 5090. The full experiment exceeds the memory budget of a 4 GiB GPU. Use fresh output directories.

```sh
python experiments/kr1k/prepare.py
python experiments/kr1k/prepare_v2.py
python experiments/kr1k/train_v2.py --out outputs/kr1k/full_v2
python experiments/kr1k/scaling.py --part pool --out outputs/kr1k/scaling_pool
```

These training and timing commands are supplied for remeasurement. They were not rerun for the final audit. A new run will not reproduce exact timing. The full catalog latency ratio of 7.64 compares with a dense scan, not an ANN index. Beam search retrieved 0/970 and the dense tower 1/970 in that comparison. Never use the timings as evidence of equal-quality retrieval.

