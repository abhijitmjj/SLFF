# Hindsight Supervision in Commodity Futures Forecasting

Empirical, theoretical, and econometric evaluation of hindsight-supervised sparse latent factor forecasting across **15 daily commodity futures markets** (2007--2026) and **17 contract-identified futures curves** (2004--2023).

The manuscript is compiled at **[`paper/main.pdf`](paper/main.pdf)** (LaTeX source in [`paper/main.tex`](paper/main.tex)), accompanied by the standalone contract-roll companion note at **[`paper/companion_roll/main.pdf`](paper/companion_roll/main.pdf)**.

---

## Repository Structure

```text
.
├── paper/                          # Manuscript source, vector figures, and compiled PDF
│   ├── main.tex                    # Master LaTeX file (52 verified references)
│   ├── main.pdf                    # Compiled manuscript
│   ├── references.bib              # Verified BibTeX bibliography
│   ├── sections/                   # Modular sections 01--09 and Appendices A--D
│   ├── tables/                     # Result tables (booktabs)
│   ├── figures/                    # 14 vector PDF figures
│   └── companion_roll/             # Standalone contract-roll companion note
├── slff/                           # Econometric, regularization, and synthetic SNR modules
│   ├── econometrics.py             # Clark--West, HLN-DM, Hansen MCS, PT, 3-seed ensemble
│   ├── ridge_audit.py              # Expanded Ridge & AR-Ridge regularization study
│   ├── snr_experiment.py           # Controlled synthetic SNR regime transition
│   └── generate_new_figures.py     # Vector PDF generator for econometric/Ridge/SNR figures
├── replication/                    # Public-data inputs, dated forecast ledgers, and scripts
│   ├── data/, output/, studies/, breadth/, verification/
│   └── studies/audit_upgrades/     # Econometric, Ridge, and SNR study outputs (CSV/JSON)
├── tests/                          # Automated pytest suite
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

To rebuild the standalone contract-roll companion note:

```sh
cd paper/companion_roll
pdflatex main && pdflatex main
```

### 5. Base neural fits (`replication/`)

All raw hash-pinned public inputs, dated prediction ledgers, calibration controls, and scoring scripts are provided in `replication/` (see `replication/README.md`). Rescoring and econometric checks run with the core environment; refitting the PyTorch neural models additionally requires the optional dependencies in `replication/requirements.txt` (`pip install -e ".[replication]"`).
