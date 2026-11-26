# EGFL without PU learning

Code of the five phenotype-specific EGFL predictors without positive-unlabeled learning, from the paper *EGFL: auditable multi-label screening of Chinese functional strains under extreme negative scarcity*. Running `main.py` reproduces the "EGFL no-PU baseline" row of Table 4 and the "Baseline" column of Table 6.

## Setup

Python 3.14 and an NVIDIA GPU with CUDA (the MLP predictors draw their random numbers from the CUDA generator).

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Each predictor is evaluated with 3×10 stratified group cross-validation at the fixed threshold 0.5. Runtime is about 3 minutes on an RTX 5060.

| Option | |
| --- | --- |
| `--labels acid_tolerance,bile_tolerance` | run selected phenotypes (default: all five) |
| `--out PATH` | results file (default `results/results.json`) |
| `--device cpu` | run without a GPU; the MLP predictors then give other numbers |

## Result

```
device: cuda (NVIDIA GeForce RTX 5060)
Phenotype            Predictor                Feature view         Folds      BA
acid_tolerance       RF                       ProbioSML presence      30  0.6509
bile_tolerance       RF                       ProbioSML presence      29  0.6878
adhesion             RF                       ProbioSML soft          30  0.7763
antimicrobial        MLP128 (3-seed mean)     ProbioSML presence      30  0.5716
immune_modulation    RF-MLP512 fusion (x8)    ProbioSML presence      25  0.6335
Mean                                                                      0.6640
results written to <folder>/results/results.json
```

`results/results.json` also stores the balanced accuracy of every fold.

## Settings

- RF: 500 trees, minimum leaf size 6, feature sampling fraction 0.6.
- MLP: two hidden layers (128/64 or 512/256), GELU, dropout 0.3, AdamW (learning rate 0.05, weight decay 1e-3), 300 full-batch epochs.
- Immune modulation: probability = 0.5 × RF + 0.5 × mean of eight MLP512 members.

## Data

`data/` holds the 654 strains × 1,072 ProbioSML features (presence and soft score), the five phenotype labels with their observation masks, the biological-group assignments and the A/B evidence tiers.
