# MH6832 Assignment 1 — Reproducible Numerical Project

Working draft for three tasks in one common 10-stock binomial market. Review and understand before individual submission.

## Files
- `market.py`: shared parameters, exact enumeration of 2^10 outcomes, transition and reward, episode simulator.
- `task1.py`: value iteration, Figure 1.
- `task2.py`: policy iteration, Figure 2 and Table 1 outputs.
- `task3.py`: first-visit Monte Carlo control, Figure 3 and Table 2 outputs.
- `report.tex`: editable LaTeX report draft.
- `report.pdf`: two-page PDF preview.

## Setup and exact commands
Python 3.10+; `numpy` and `matplotlib`.
```
python -m pip install numpy matplotlib
python task1.py
python task2.py
python task3.py
```
Run in this order from the project folder. Each script prints values and generates plot files.

## Shared model
10 independent stocks; L=50, H=61, x0=55, integer grid 50..60. Gamma=0.9, alpha=0.025. Stock up probabilities linearly spaced 0.51..0.69 (distinct); up returns 0.10..0.15; down returns -0.07..-0.10. Four portfolio actions are defined in `market.py`. Uninvested cash earns zero. Pre-projection wealth y determines utility reward; only the next budget is floored. Low/High are absorbing.

## Experiment settings
Task 1: v0=0, sup-norm tolerance 1e-10. Task 2: first-feasible initial deterministic policy, exact linear-system evaluation, keep old action in numerical ties (tolerance 1e-11). Task 3: 12,000 episodes each, seeds 301/302/303; exploring starts uniform over all feasible (state,action) pairs; fixed epsilon 0.1 and 0.3, from x0; first-visit sample mean. Checkpoints 0,100,500,2000,6000,12000. Frozen policies evaluated exactly using known market law. Fresh evaluation: 3,000 episodes each, seed 444.

## Reproducibility notes
The two epsilon-greedy policies retain exploration during evaluation. The exploring-starts policy is deterministic after each update. A fixed nonzero epsilon may produce a persistent gap relative to the optimal deterministic policy. The report PDF is a preview, not a verified rendering of the professor's original template: transfer content into that template before submitting. Review academic-integrity and AI-assistance disclosure requirements.
