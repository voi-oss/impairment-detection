# Impairment detection

<p align="center">
  <a href="https://arxiv.org/abs/2609.38276"><img src="https://img.shields.io/badge/arXiv-2609.38276-b31b1b?style=flat-square" alt="arXiv 2609.38276"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green?style=flat-square" alt="Code License"/></a>
  <a href="LICENSE-CC-BY-4.0.txt"><img src="https://img.shields.io/badge/Data%20License-CC%20BY%204.0-orange?style=flat-square" alt="Data License"/></a>
  <img src="https://img.shields.io/badge/Python-3.10-yellow?style=flat-square" alt="Python 3.10"/>
</p>

Code and data to reproduce the results from ["Kinematic Signatures of Impairment: Detecting Alcohol Intoxication in E-Scooter Riders from Onboard Sensor Signals"](https://arxiv.org/abs/2609.38276) (arXiv preprint).

This was a controlled experiment where participants consumed a low and a higher dose of alcohol, then completed a series of tasks on our e-scooter in a controlled setting while we recorded sensor data. To detect alcohol-induced impairment, we compute per-channel permutation entropy (PE) on 9 sensor channels, apply sober-baseline centring (SBC, each rider's trials centred on their first sober trial), select channels associated with dose beyond trial-order (practice) effects within each training fold, and evaluate detection (Sober vs impaired, Sober vs High) using leave-one-participant-out (LOPO) cross-validation (CV).

## Table of contents

- [Impairment detection](#impairment-detection)
  - [Table of contents](#table-of-contents)
  - [Setup](#setup)
  - [Data](#data)
  - [Experiments](#experiments)
  - [Notebooks](#notebooks)
  - [Association with dose (entropy)](#association-with-dose-entropy)
  - [Association with dose (SD)](#association-with-dose-sd)
  - [Detection (LOPO CV)](#detection-lopo-cv)
  - [Paper](#paper)
  - [How to cite](#how-to-cite)
  - [License](#license)

## Setup

The dataset is stored with [Git LFS](https://git-lfs.com/). Install it first, then clone the repository so the `.parquet` file is fetched:

```bash
git lfs install
git clone https://github.com/voi-oss/impairment-detection.git
cd impairment-detection
```
> **Note:** If you cloned before installing Git LFS, run `git lfs pull` to download the data.

Run the following commands to create a virtual environment and install dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pre-commit install
```
> **Note:** When running notebooks, ensure the kernel is set to use the `.venv` environment.

## Data
- **Location**: `data/`
  - **`data.parquet`**: Time index (ms) and sensor data sampled at 100 Hz for 141 rides from 25 participants — accelerometer (`ax`, `ay`, `az`), gyroscope (`rx`, `ry`, `rz`), `throttle`, `brake_l` and `brake_r`. Each ride has a `ride_id`, `participant_id`, `run` (condition: Sober, Low, High) and `trial` (1 or 2). Valid trials per condition: 45 Sober, 50 Low, 46 High (see `trial_counts.ipynb`).

## Experiments
Run all notebooks. Rendered notebooks are written to `output/` (existing outputs are skipped, delete them to rerun):

```bash
python run_notebooks.py notebooks/*.ipynb
```

Precomputed results (rendered notebooks) are available in `results/`.

## Notebooks
- **Location**: `notebooks/`
  - **`trial_counts.ipynb`**: Valid trials per participant and condition.
  - **`entropy_stats.ipynb`**: Permutation entropy per channel, boxplots by condition and association with dose.
  - **`sd_stats.ipynb`**: Per-channel standard deviation (SD), boxplots by condition and association with dose.
  - **`top_entropy.ipynb`**: Baseline detector using the single entropy channel most associated with dose, chosen within each training fold (LOPO CV).
  - **`top_sd.ipynb`**: Same as above for SD (LOPO CV).
  - **`sum_entropy.ipynb`**: Baseline detector that sums the selected entropy channels (LOPO CV).
  - **`sum_sd.ipynb`**: Baseline detector that sums the selected SD channels, standardised within each training fold (LOPO CV).
  - **`entropy_lr.ipynb`**: Logistic regression on entropy features (LOPO CV).
  - **`entropy_svm.ipynb`**: SVM on entropy features (LOPO CV).
  - **`sd_lr.ipynb`**: Logistic regression on SD features (LOPO CV).
  - **`sd_svm.ipynb`**: SVM on SD features (LOPO CV).

## Association with dose (entropy)

Spearman partial correlation between PE and dose, controlling for participant and trial order (practice). One-sided test (H1: entropy decreases with dose), Holm-Bonferroni corrected across the 9 channels; 95% CIs are unadjusted.

| Feature    | r     | 95% CI         | p (Holm)    |
|------------|------:|---------------:|------------:|
| ax         | −0.48 | [−0.61, −0.32] | < 0.001     |
| ay         | −0.26 | [−0.42, −0.08] | 0.017       |
| az         | −0.35 | [−0.50, −0.18] | < 0.001     |
| rx         | −0.17 | [−0.34, 0.01]  | 0.19        |
| ry         | −0.11 | [−0.28, 0.08]  | 0.52        |
| rz         | −0.14 | [−0.32, 0.04]  | 0.33        |
| throttle   | 0.01  | [−0.17, 0.20]  | 1.00        |
| brake_l    | 0.07  | [−0.12, 0.25]  | 1.00        |
| brake_r    | 0.18  | [−0.01, 0.35]  | 1.00        |

Holm-adjusted p-values are capped at 1.

![Permutation entropy by sensor and condition](figures/entropy_boxplots.png)

## Association with dose (SD)

Same procedure as above, with one-sided H1: SD increases with dose.

| Feature    | r     | 95% CI         | p (Holm)    |
|------------|------:|---------------:|------------:|
| ax         | 0.41  | [0.24, 0.55]   | < 0.001     |
| ay         | −0.05 | [−0.23, 0.13]  | 1.00        |
| az         | 0.17  | [−0.01, 0.34]  | 0.24        |
| rx         | 0.19  | [0.00, 0.36]   | 0.18        |
| ry         | 0.16  | [−0.02, 0.33]  | 0.26        |
| rz         | 0.05  | [−0.13, 0.23]  | 1.00        |
| throttle   | 0.09  | [−0.09, 0.27]  | 0.85        |
| brake_l    | −0.06 | [−0.24, 0.12]  | 1.00        |
| brake_r    | 0.03  | [−0.16, 0.21]  | 1.00        |

Holm-adjusted p-values are capped at 1.

![Standard deviation by sensor and condition](figures/sd_boxplots.png)

## Detection (LOPO CV)

With SBC, each rider's trials are centred on their first sober trial, which is used only for calibration (the boxplots above centre on the mean of each rider's sober trials). Channels are selected within each training fold using the test above (p (Holm) < 0.05). Folds (of 25) in which each channel was selected:

| Feature | ax | ay | az | rx | ry | rz | throttle | brake_l | brake_r |
|---------|---:|---:|---:|---:|---:|---:|---------:|--------:|--------:|
| PE      | 25 | 24 | 25 | 0  | 0  | 0  | 0        | 0       | 0       |
| SD      | 25 | 0  | 0  | 1  | 0  | 0  | 0        | 0       | 0       |

The SD sum therefore collapses to the single channel ax in 24/25 folds. The top-channel baselines select ax in all 25 folds, for both PE and SD. AuROC and recall at FPR ≤ 0.1 on Sober trials, with 95% CIs from a bootstrap clustered over participants.

| Method            | Sober vs impaired AuROC | Recall @ FPR ≤ 0.1 | Sober vs High AuROC | Recall @ FPR ≤ 0.1 |
|-------------------|-------------------------|--------------------|---------------------|--------------------|
| Top entropy (ax)  | 0.88 [0.79, 0.95]       | 0.64 [0.30, 0.87]  | 0.95 [0.90, 0.99]   | 0.85 [0.51, 0.98]  |
| Sum entropy       | 0.87 [0.79, 0.94]       | 0.60 [0.44, 0.88]  | 0.95 [0.90, 0.99]   | 0.85 [0.62, 1.00]  |
| Entropy + LR      | 0.88 [0.81, 0.95]       | 0.61 [0.37, 0.93]  | 0.95 [0.91, 0.99]   | 0.85 [0.53, 1.00]  |
| Entropy + RBF SVM | 0.83 [0.71, 0.93]       | 0.47 [0.19, 0.89]  | 0.87 [0.76, 0.97]   | 0.59 [0.17, 0.98]  |
| Top SD (ax)       | 0.64 [0.54, 0.74]       | 0.27 [0.11, 0.45]  | 0.72 [0.61, 0.84]   | 0.33 [0.15, 0.60]  |
| Sum SD            | 0.64 [0.54, 0.74]       | 0.28 [0.12, 0.44]  | 0.71 [0.61, 0.82]   | 0.35 [0.17, 0.57]  |
| SD + LR           | 0.62 [0.53, 0.73]       | 0.26 [0.10, 0.43]  | 0.70 [0.59, 0.81]   | 0.30 [0.13, 0.55]  |
| SD + RBF SVM      | 0.61 [0.49, 0.72]       | 0.30 [0.00, 0.46]  | 0.65 [0.50, 0.79]   | 0.30 [0.00, 0.50]  |

## Paper

The preprint is available on arXiv: [https://arxiv.org/abs/2609.38276](https://arxiv.org/abs/2609.38276).

## How to cite

If you use this code, data, or ideas in your work, please cite:

```bibtex
@misc{pai2026kinematicsignaturesimpairmentdetecting,
      title={Kinematic signatures of impairment: Detecting alcohol intoxication in e-scooter riders from onboard sensor signals},
      author={Rahul Rajendra Pai and Marco Dozza and Alexander Rasch and Ali Mohammadi and Marco Capuccini},
      year={2026},
      eprint={2609.38276},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.38276},
}
```

## License
- **Code**: [MIT](LICENSE).
- **Data** (`data/`): [CC BY 4.0](LICENSE-CC-BY-4.0.txt).
