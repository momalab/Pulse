# PULSE

This repository is the Proof-of-Concept (PoC) implementation of the paper titled “PULSE: Support-Calibrated Class Prior-Free Positive-Unlabeled Learning with Hard-Negative Ranking and Lower-Tail Coverage”.

This paper is accepted at the 35th ACM International Conference on Information and Knowledge Management (CIKM 2026), held November 7–11, 2026, in Rome, Italy.

The bibliography will be added later. For any queries, please contact [sg8466@nyu.edu](mailto:sg8466@nyu.edu).

## Environment

Python 3.10 or newer version is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data

Run commands from the repository root. Datasets are not included due to size.

Place HSI/UAV data as follows:

```text
Data/
  UAVData/
    WHU-Hi-HongHu/
      WHU-Hi-HongHu.tif
      WHU-Hi-HongHu_gt.tif
    WHU-Hi-HanChuan/
      WHU-Hi-HanChuan.tif
      Train100.tif
      Test100.tif
    WHU-Hi-LongKou/
      WHU-Hi-LongKou.tif
      Train100.tif
      Test100.tif
  HSIData/
    IndianPines/
      Indian_pines_corrected.mat
      Indian_pines_gt.mat
    PaviaUniversity/
      PaviaU.mat
      PaviaU_gt.mat
```

The LongKou loader accepts both the configuration aliases `WHU-Hi-LongKou`, `LKTrain100`, and `LKTest100` and the TIFF filenames shown above. 

For CIFAR-10, the default `auto` source first uses an existing local dataset and otherwise uses `uoft-cs/cifar10` through Hugging Face Datasets. Local files must be placed at either:

```text
Data/RGB/cifar10/cifar-10-python.tar.gz
```

or:

```text
Data/RGB/cifar10/cifar-10-batches-py/
```

## Reproduce the main experiments

Run all 19 HSI/UAV tasks for 500 epochs, two parallel processes, and one Torch thread per process:

```bash
python run.py hsi --seed 2333 --epochs 500 --jobs 2 --threads 1 --interop-threads 1
```

Run selected HSI/UAV tasks:

```bash
python run.py hsi --tasks hanchuan-2 paviauniversity-2 --jobs 2
```

Run CIFAR-10 with the paper protocol:

```bash
python run.py cifar10 --seed 2333 --epochs 200
```

The CIFAR-10 protocol treats classes `{0, 1, 8, 9}` as positive and `{2, 3, 4, 5, 6, 7}` as non-target, with 900 labeled positives, 45,000 unlabeled training samples, 120 steps per epoch, and a 7-layer CNN.

Main outputs are written under:

```text
results/hsi/
results/hsi_comparison/
results/cifar10/
results/cifar10_comparison/
```

## Targeted configurations and ablations

Run the supplied targeted precision configurations:

```bash
python run.py hsi-targeted --seed 2333 --epochs 500 --jobs 2
```

Run the component removals used by the paper’s ablation analysis:

```bash
python run.py hsi-ablation --scope paper --seed 2333 --epochs 500 --jobs 2
```

The uploaded codebase used a different six-task focused ablation set. Its exact task-to-removal mapping remains available with:

```bash
python run.py hsi-ablation --scope supplied --seed 2333 --epochs 500 --jobs 2
```

Use `--all` with either scope to run all five retained removals on every task in that scope.

Reports can be regenerated using:

```bash
python compare_hsi.py
python compare_cifar.py
```

## Source layout

```text
run.py                    Training entry point
compare_hsi.py            HSI/UAV report generator
compare_cifar.py          CIFAR-10 report generator
plot_ablation.py          Component-removal plot generator
summarize_targeted.py     Targeted-run summary
pulse/config.py           CIFAR-10 and 19-task HSI/UAV configuration factory
pulse/hsi/                HSI/UAV data, model, objective, trainer, and utilities
pulse/cifar/              CIFAR-10 data, model, objective, trainer, and utilities
```
