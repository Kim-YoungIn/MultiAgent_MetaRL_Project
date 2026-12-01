# Multi-Agent Meta-Reinforcement Learning

Empirical study of exploration, experience utilization, task diversity, and permutation equivariance in repeated multi-agent games.

## Repository Layout

- `src/mamrl/` — Environments (`delayed_response.py`, `multi_barrier.py`, `stage_lock.py`, `ordinal_games.py`, `semantic_games.py`, `symmetric_ma.py`), agents (`drqn_rl2.py`, `ppo_rl2.py`, `baselines_v3.py`), exact dynamic-programming evaluation (`eval/exact_dp.py`), and study runners (`study_*.py`).
- `configs/` — Declarative JSON experiment configurations.
- `results/` — Sealed aggregate CSV tables and manifests for all reported experiments (checkpoints and raw rollouts stay under gitignored `runs/`).
- `report/` — Multi-agent section LaTeX source (`section.tex`, `references_ma.bib`, `figures/`) and the combined report PDF (`main.pdf`).
- `scripts/plot_marl_section.py` — Reproduces both vector figures in `report/figures/` directly from sealed CSV tables in `results/`.
- `docs/` — Prior legacy synthesis (`PRIOR_FINDINGS.md`; full legacy archive preserved at git tag `archive/v0.9-legacy-studies`) and verified bibliography (`REFERENCES.md`).
- `tests/` — Unit, gradient finite-difference, environment contract, and report-consistency tests.

## Setup and Verification

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -q
```

## Reproducing Figures and Studies

Regenerate the two multi-agent figures from the sealed CSV tables:

```bash
MPLCONFIGDIR=/tmp/mpl python scripts/plot_marl_section.py
```

Run individual sealed studies (each reads its declarative JSON config under `configs/` and writes checkpoints under `runs/`):

```bash
PYTHONPATH=src python -m mamrl.study_v3 --config configs/core_v3.json
PYTHONPATH=src python -m mamrl.study_equiv_untie_maml --config configs/equiv_untie_maml.json
PYTHONPATH=src python -m mamrl.study_ccs_utilization --config configs/ccs_utilization.json
PYTHONPATH=src python -m mamrl.study_ccs_followup --config configs/ccs_followup.json
```
