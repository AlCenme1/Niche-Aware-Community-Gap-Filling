# Niche-Aware Community Gap-Filling

Official code, genome-scale metabolic reconstructions, numerical verifications, and reproducible benchmark pipelines for:

> **Niche-Aware Community Gap-Filling: Duality, Price Certificates, Strategic Consistency and Thermodynamic Robustness**  
> Alex A. Centeno-Mejía  
> Doctorado en Modelamiento Matemático Aplicado, Universidad Católica del Maule, Talca, Chile
> Laboratorio de Genómica y Ecología Microbiana Aplicada, Universidad Católica del Maule, Talca, Chile

---

## Overview

Standard metabolic gap-filling completes a non-growing genome-scale metabolic model (GEM) by returning a single minimum-weight reaction set. This repository implements the unified **niche-aware community gap-filling** framework that replaces single-solution gap-filling with:

1. **Exact hypergraph duality** between all inclusion-minimal obstructions $\mathcal{B}$ and all inclusion-minimal completions $\mathcal{G} = \operatorname{Tr}(\mathcal{B})$ across monotone layers (stoichiometric, autarkic, cooperative, thermodynamic TMFA, and elementary conversion modes).
2. **Polyhedral price certificates** (vertices of the alternative polyhedron $Q$) diagnosing metabolic lesions via Farkas shadow prices $\pi_m$ and certifying obligate cross-feeding via private pool valuations.
3. **Strategic consistency without a referee** in the rationed-availability game $\Gamma_\theta(G)$, including genome-scale detection of **microbial Braess collapses** where adding a higher-yield pathway or salvage transporter extinguishes dependent partners.
4. **Salt-in thermodynamic robustness** via minimax max–min driving force (MDF) duality and exact static vs. adaptive robust counterparts for unknown activity coefficients in multimolar KCl halophiles using **eQuilibrator 3.0**.

---

## Repository structure

```text
Niche-Aware-Community-Gap-Filling/
├── running_example.py                  # Full numerical verification + Figures 3–7 (running example)
├── benchmark/
│   ├── run_full_benchmark.py           # Leak-free 9-halophile MILP, duality, Q vertices, Braess scan
│   ├── run_thermo_benchmark.py         # eQuilibrator 3.0 syntrophic window + 256-vertex adaptive MDF
│   ├── plot_benchmark_figures.py       # Generates Figures 8–9 from benchmark JSON outputs
│   └── results/
│       ├── full_benchmark.json         # Verified genome-scale benchmark output (653.2 s)
│       └── thermo_benchmark.json       # Verified eQuilibrator 3.0 thermodynamic output
├── models/                             # Nine BiGG-namespace CarveMe halophilic reconstructions (SBML)
│   ├── iSRU780.xml                     # Salinibacter ruber (gapped DHA producer)
│   ├── HQ.xml                          # Haloquadratum walsbyi (gapped archaeon)
│   ├── Halomicrobium.xml               # Prototroph
│   ├── Spiribacter.xml                 # Prototroph (forced D-alanine overflow; Braess scan target)
│   ├── Roseovarius.xml                 # Prototroph
│   ├── Puniceicoccus.xml               # Prototroph
│   ├── Oceanicola.xml                  # Prototroph
│   ├── Gracilimonas.xml                # Prototroph
│   └── Arhodomonas.xml                 # Prototroph
├── results/
│   ├── summary.json                    # Running example numerical verification summary
│   └── verification_report.txt         # Detailed theorem-by-theorem check log
├── figs/                               # Generated publication-grade vector PDF figures
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

Python 3.10+ (tested on Python 3.11) is recommended. Create a virtual environment or Conda environment and install the dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `benchmark/run_full_benchmark.py` uses the universal bacterial and archaeal reaction universes bundled with `carveme` (`universe_bacteria.xml.gz` and `universe_archaea.xml.gz`) and solves all linear and mixed-integer linear programs using open-source solvers (**HiGHS** via `scipy.optimize` and **GLPK** via `cobra`).

---

## Reproducing all results and figures

### 1. Running example (Theorems 3.1–8.3 and Figures 3–7)
```bash
python running_example.py
```
Verifies all theoretical results on the 11-metabolite, 18-reaction glycerol–DHA community and regenerates `figs/fig_hypergraphs.pdf`, `figs/fig_certificates.pdf`, `figs/fig_strategic.pdf`, `figs/fig_thermo.pdf`, `figs/fig_toy.pdf`, and `results/verification_report.txt`.

### 2. Nine-species hypersaline genome-scale benchmark (Section 9.1–9.2, 9.4)
```bash
python benchmark/run_full_benchmark.py
```
Runs the complete leak-free MILP benchmark ($M=20$ with exact post-solve pure-LP verification), Berge–Reiter hypergraph dualisation, Farkas shadow-price certification, prototroph secretome collapse audit, and 903-reaction genome-scale Braess scan on *Spiribacter* (~11 minutes on a standard workstation). Writes `benchmark/results/full_benchmark.json`.

### 3. Empirical salt-in thermodynamics via eQuilibrator 3.0 (Section 9.3)
```bash
python benchmark/run_thermo_benchmark.py
```
Retrieves Component Contribution standard Gibbs energies ($\mathrm{pH}=7.0$, $\mathrm{pMg}=3.0$, $I=0.25\ \mathrm{M}$) for `GLYCDx` and the seven-step DHA-to-pyruvate glycolytic pathway, computes the real syntrophic $[\mathrm{DHA}]$ window, and evaluates exact static and $2^8=256$-vertex adaptive robust MDF across 51 salinity uncertainty levels. Writes `benchmark/results/thermo_benchmark.json`.

### 4. Benchmark publication figures (Figures 8–9)
```bash
python benchmark/plot_benchmark_figures.py
```
Generates `figs/fig_benchmark_community.pdf` and `figs/fig_benchmark_thermo.pdf` directly from the JSON outputs.

---

## Key benchmark findings

| Workflow | Min. added rxns (`iSRU780` + `HQ`) | Completions reported | Survives without referee? |
|---|---:|---:|:---:|
| CarveMe individual | 6 + 8 = **14** | 1 (arbitrary) | Yes (100% autarkic) |
| Cooperative min-weight | 4 + 1 = **5** (−64%) | 1 (arbitrary) | **No** (0.0000 / 0.0000 h⁻¹) |
| **Niche-aware framework (ours)** | 6 + 8 = **14** (Nash-valid) | **9,600** via **30** obstructions (320× compression) | **Yes** (filtered + shadow-priced) |

- **Secretome crash without referee:** 115 → 12 secretable organic metabolites (−89.6%), only 5 forced overflow metabolites.
- **Genome-scale Braess collapse:** 3 single-reaction D-alanine salvage transporters (`DALAt2pp`, `DALAt2r`, `DALAabcpp`) out of 903 candidates raise *Spiribacter* growth by +0.06% while collapsing forced D-alanine overflow by −99.7%.
- **Salt-in thermodynamic buffering:** Real `GLYCDx`–`DHAK` syntrophic window spans (0.07, 160) μM (optimal margin 9.64 kJ/mol at 3.0 μM); adaptive intermediate charge cancellation sustains positive driving force (+0.19 kJ/mol at $s=0.25$) well beyond static box collapse ($s=0.121$).

---

## Funding and citation

This work was supported by ANID BECAS/DOCTORADO NACIONAL (No. 21240906, 2024), Chile.

```bibtex
@article{CentenoMejia2026,
  author  = {Centeno-Mej{\'i}a, Alex A.},
  title   = {Niche-Aware Community Gap-Filling: Duality, Price Certificates, Strategic Consistency and Thermodynamic Robustness},
  year    = {2026},
  note    = {Manuscript submitted; code and models at https://github.com/AlCenme1/Niche-Aware-Community-Gap-Filling}
}
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).
