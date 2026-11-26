# EGFL with PU learning

Code of the five phenotype-specific EGFL predictors with two-stage spy-based positive-unlabeled (PU) learning, from the paper *EGFL: auditable multi-label screening of Chinese functional strains under extreme negative scarcity*. Running `main.py` reproduces the PU settings of Table 3, the "EGFL +PU" and "EGFL no-PU baseline" rows of Table 4, and the PU ablation of Table 6.

## Setup

Python 3.14 and an NVIDIA GPU with CUDA (the spy sample and the MLP predictors draw their random numbers from the CUDA generator).

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

For each phenotype the no-PU baseline and the +PU predictor are evaluated on the same 3×10 stratified group folds at the fixed threshold 0.5. Runtime is about 7 minutes on an RTX 5060.

| Option | |
| --- | --- |
| `--labels acid_tolerance,bile_tolerance` | run selected phenotypes (default: all five) |
| `--out PATH` | results file (default `results/results.json`) |
| `--device cpu` | run without a GPU; the numbers then differ from those below |

## Result

```
device: cuda (NVIDIA GeForce RTX 5060)
Phenotype            Baseline     +PU Mean diff      SD                 95% CI P(diff>0)  Tier
acid_tolerance         0.6509  0.6556   +0.0047  0.0220     [-0.0009, +0.0136]     0.922  Significant
bile_tolerance         0.6878  0.7606   +0.0729  0.1546     [+0.0223, +0.1327]     0.999  Significant
adhesion               0.7763  0.7876   +0.0113  0.0677     [-0.0043, +0.0381]     0.758  Effective
antimicrobial          0.5716  0.6344   +0.0628  0.1280     [+0.0208, +0.1113]     0.999  Significant
immune_modulation      0.6335  0.6338   +0.0003  0.0118     [-0.0043, +0.0049]     0.549  Non-inferior
Mean                   0.6640  0.6944   +0.0304  0.0346     [+0.0043, +0.0572]    >0.999  Significant
results written to <folder>/results/results.json
```

`results/results.json` also stores the balanced accuracy of every fold.

## PU settings

| Phenotype | Predictor | Feature view | Spy fraction ρ | Spy-score quantile q |
| --- | --- | --- | --- | --- |
| Acid tolerance | RF (500 trees) | ProbioSML presence | 0.10 | 8% |
| Bile tolerance | RF (500 trees) | ProbioSML presence | 0.275 | 11% |
| Adhesion | RF (500 trees) | ProbioSML soft score | 0.07 | 0.1% |
| Antimicrobial activity | MLP128 (three-seed mean) | ProbioSML presence | 0.125 | 25% |
| Immune modulation | RF-MLP512×8 fusion | ProbioSML presence | 0.14 | 0.25% |

Stage 1 fits a linear scorer with the spies labelled 0; unlabelled strains scoring below the q-th percentile of the spy scores enter training as negatives with the weight factor 0.25. The predictors and their settings are those of `EGFL-noPU`.

## Data

`data/` holds the 654 strains × 1,072 ProbioSML features (presence and soft score), the five phenotype labels with their observation masks, the biological-group assignments and the A/B evidence tiers.
