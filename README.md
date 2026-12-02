# Commodity Futures Forecasting: Contract Rolls & Hindsight Supervision

Public-data replication repository supporting **two independent, non-overlapping manuscripts** on commodity futures forecasting benchmarks and neural supervision:

1. **Paper 1 (Contract Rolls — standalone short paper):** **[`paper/companion_roll/main.pdf`](paper/companion_roll/main.pdf)** (6 pages, 3 figures, 1 table)  
   *Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts* — Evaluates active front-month quotes versus fixed origin-contract targets across 17 contract-identified `pysystemtrade` commodity futures markets (2004--2023), demonstrating that apparent curve-model gains over persistence vanish on fixed contracts and are outperformed by a zero-parameter expected roll-jump rule.

2. **Paper 2 (Hindsight Supervision — full empirical & theoretical study):** **[`paper/main.pdf`](paper/main.pdf)** (12 figures, 15 tables, 52 verified references)  
   *When Does Hindsight Supervision Help Commodity Futures Forecasting? Evidence from Matched Neural Controls, Latent Factor Audits, and Signal-to-Noise Transitions* — Evaluates training-time hindsight teachers versus matched direct controls across 15 daily commodity futures markets (2007--2026), with exact solver/alignment propositions, causal code-zeroing interventions, latent factor validity audits, recurrent amplitude-calibration controls, econometric MCS/CW/HLN/PT inference, expanded Ridge regularization, `Chronos-Bolt-Tiny`, and a controlled synthetic SNR transition experiment.

---

## Repository Structure

```text
.
├── paper/
│   ├── companion_roll/             # Paper 1: standalone contract-roll paper (ready for arXiv/JFM)
│   │   ├── main.tex, main.pdf
│   │   └── canola_roll.pdf, target_results.pdf, roll_controls.pdf
│   ├── main.tex, main.pdf          # Paper 2: standalone hindsight-supervision paper
│   ├── references.bib              # 52 verified BibTeX entries (Paper 2)
│   ├── sections/                   # Modular sections 01--09 and Appendices A--D (Paper 2)
│   ├── tables/                     # 11 booktabs files / 15 tables (Paper 2)
│   └── figures/                    # 12 vector PDF figures (Paper 2; zero overlap with Paper 1)
├── slff/                           # Econometric, regularization, and synthetic SNR modules
│   ├── econometrics.py             # Clark--West, HLN-DM, Hansen MCS, PT, 3-seed ensemble
│   ├── ridge_audit.py              # Expanded Ridge & AR-Ridge regularization study
│   ├── snr_experiment.py           # Controlled synthetic SNR regime transition
│   └── generate_new_figures.py     # Vector PDF generator for econometric/Ridge/SNR figures
├── replication/                    # Public-data inputs, dated forecast ledgers, and scripts
│   ├── data/, output/, studies/, breadth/, verification/
│   └── studies/audit_upgrades/     # Econometric, Ridge, and SNR study outputs (CSV/JSON)
├── tests/                          # Automated pytest suite (15 tests)
├── main.py                         # CLI entry point for econometrics, Ridge, SNR, and figures
└── pyproject.toml                  # Python 3.13+ package metadata and dependencies
```

---

## Reproducibility

Requires Python 3.13+ (see `pyproject.toml`) and TeX Live (`pdflatex`, `bibtex`) to rebuild the PDFs.

### 1. Environment setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run automated tests

```sh
python -m pytest -v
```

### 3. Re-run econometric, regularization, and synthetic SNR studies

```sh
python main.py all          # Runs econometrics, ridge, snr, and figures stages
# Or run individual stages:
python main.py econometrics # Clark--West, HLN-DM, Hansen MCS, PT, 3-seed ensemble
python main.py ridge        # Expanded Ridge & AR-Ridge penalty-grid sensitivity
python main.py snr          # Controlled synthetic SNR transition (5 seeds x 6 SNRs)
python main.py figures      # Regenerates econometric, Ridge, and SNR vector PDFs
```

### 4. Recompile both papers

```sh
# Paper 1 (Contract Rolls)
cd paper/companion_roll
pdflatex main && pdflatex main

# Paper 2 (Hindsight Supervision)
cd ../
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### 5. Base neural fits and contract-roll pipeline (`replication/`)

All raw hash-pinned public inputs, dated prediction ledgers, calibration controls, contract-identified curve scripts (`breadth/redesign_curve/`), and scoring routines are provided in `replication/` (see `replication/README.md`). Scoring, contract-roll fitting, and econometric checks run with the core environment; refitting the PyTorch neural models additionally requires `replication/requirements.txt` (`pip install -e ".[replication]"`).
