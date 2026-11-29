# SemEval-2027 Task 2 (DiCo-NLI), Team 2, CSCI 5832

Clement Canel, Indo Park

Our system for Track 1 (English). Each example is a phrase pair (text1, text2) labeled EQUIVALENCE,
FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT or NEGATIVE_OTHER. Metrics: weighted F1, SoftCons, HardCons.

## Setup

We ran everything on a Colab T4. `notebooks/colab_run.ipynb` runs the whole pipeline, or:

```bash
git clone https://github.com/clementcanel/semeval2027-task2-dico-nl.git
cd semeval2027-task2-dico-nl
bash setup_data.sh               
pip install -r requirements.txt  
```

## Running

| Step | Command |
|---|---|
| Baselines | `python src/baselines.py` |
| One model | `python src/train.py --model microsoft/deberta-v3-base --lr 3e-5 --seed 1` |
| Full grid | `python src/run_experiments.py` |
| Tables | `python src/aggregate.py` (writes `results/tables.md`) |
| Error analysis | `python src/analyze.py --run <run> --decoding indep` |

`run_experiments.py` skips runs that already finished.

## Method

- Models: DeBERTa-v3-base, BART-large, OPT-125M, fine-tuned as 4-way classifiers.
- 5 epochs, batch 32, AdamW, best epoch picked on validation F1.
- Learning-rate grid on seed 1, then seeds 2 and 3 at the best rate.
- Joint decoding: both directions of a pair get one consistent label pair, chosen from the model's probabilities.

## Results (dev, mean of 3 seeds)

| System | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Length rule | 0.467 | 1.000 | 0.614 |
| Feature logistic regression | 0.522 | 0.968 | 0.679 |
| BART-large, joint | 0.473 | 1.000 | 0.615 |
| OPT-125M, joint | 0.752 | 0.905 | 0.782 |
| DeBERTa-v3-base | 0.811 | 0.887 | 0.828 |
| DeBERTa-v3-base, joint | 0.812 | 0.928 | 0.851 |

Joint decoding raises DeBERTa's HardCons by 0.018 (bootstrap 95% CI 0.004 to 0.036) and leaves F1 unchanged.
Standard deviations and the learning-rate grid are in `results/tables.md`; confusion matrices and error lists
are in `results/analysis/`.

## Notes

- Dev is only used for final scores. Validation is 305 rows from train (`splits/val_ids.txt`), split so the two
  directions of a pair stay together.
- `instance_id` and `pair_id` are never model inputs. `pair_id` is only used to pair rows for joint decoding.
- Scores come from the official scorer.
- Task data and scorer: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI (GPL-3.0), not copied here.
