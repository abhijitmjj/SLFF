# Hindsight Supervision in Commodity Futures Forecasting (SLFF)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Companion Paper](https://img.shields.io/badge/Companion%20arXiv-2612.04031-b31b1b.svg)](https://arxiv.org/abs/2612.04031)

Public-data empirical, theoretical, and econometric evaluation of hindsight-supervised sparse latent factor forecasting across **15 daily commodity futures markets** (2007--2026), with a three-market contract-identified sensitivity check (2004--2024).

The compiled manuscript is at **[`paper/main.pdf`](paper/main.pdf)** (34 pages, 12 vector PDF figures, 15 tables, 52 verified references; LaTeX source in [`paper/main.tex`](paper/main.tex)).

> **Companion paper & repository:** The separate 17-market contract-roll benchmark paper (*Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts*) is posted at **[`arXiv:2612.04031`](https://arxiv.org/abs/2612.04031)** (DOI: [`10.48550/arXiv.2612.04031`](https://doi.org/10.48550/arXiv.2612.04031)) with its self-contained code and data at [`abhijitmjj/contract-rolls-futures`](https://github.com/abhijitmjj/contract-rolls-futures).

---

## Repository Structure

```text
.
├── paper/                          # Manuscript source, vector figures, and compiled PDF
│   ├── main.tex, main.pdf          # Master LaTeX file and compiled 34-page PDF
│   ├── references.bib              # 52 verified BibTeX entries
│   ├── sections/                   # Modular sections 01--09 and Appendices A--D
│   ├── tables/                     # 11 booktabs files (15 tables)
│   └── figures/                    # 12 vector PDF figures
├── slff/                           # Econometric, regularization, and synthetic SNR modules
│   ├── econometrics.py             # Clark--West, HLN-DM, Hansen MCS, PT, 3-seed ensemble
│   ├── ridge_audit.py              # Expanded Ridge & AR-Ridge regularization study
│   ├── snr_experiment.py           # Controlled synthetic SNR regime transition
│   └── generate_new_figures.py     # Vector PDF generator for econometric/Ridge/SNR figures
├── replication/                    # Public-data inputs, dated forecast ledgers, and scripts
│   ├── data/, output/, studies/, breadth/, verification/
│   └── studies/audit_upgrades/     # Econometric, Ridge, and SNR study outputs (CSV/JSON)
├── tests/                          # Automated pytest suite (14 tests)
├── main.py                         # CLI entry point for econometrics, Ridge, SNR, and figures
└── pyproject.toml                  # Python 3.13+ package metadata and dependencies
```

---

## Reproducibility

Requires Python 3.13+ (see `pyproject.toml`) and TeX Live (`pdflatex`, `bibtex`) to rebuild the PDF.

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

### 4. Recompile the manuscript

```sh
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### 5. Base neural fits (`replication/`)

All raw hash-pinned public inputs, dated prediction ledgers, calibration controls, and scoring scripts are provided in `replication/` (see `replication/README.md`). Scoring and econometric checks run with the core environment; refitting the PyTorch neural models additionally requires `replication/requirements.txt` (`pip install -e ".[replication]"`).

---

## License

- **Code (`slff/`, `tests/`, `main.py`, and scripts in `replication/`):** Released under the [MIT License](LICENSE).
- **Manuscript and figures (`paper/`):** Copyright © 2026 Abhijit Gupta. All rights reserved. Preprint distributed under the arXiv.org perpetual, non-exclusive license; journal versions subject to publisher terms.
- **Third-party public datasets (`replication/data/`, `replication/breadth/data_external/`, `replication/contract_check/`):** Frozen public snapshots retaining their upstream source terms (see Appendix D of `paper/main.pdf`).
