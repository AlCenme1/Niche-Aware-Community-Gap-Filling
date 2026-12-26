"""
running_example.py
==================
Complete numerical verification and high-information publication-grade figure
generation (journal style: no panel titles, dense mathematical/biological
content) for:
  "Niche-Aware Community Gap-Filling: Duality, Price Certificates,
   Strategic Consistency and Thermodynamic Robustness"

Outputs:
  - figs/fig_hypergraphs.pdf  (and figs/preview/fig_hypergraphs.png)
  - figs/fig_certificates.pdf (and figs/preview/fig_certificates.png)
  - figs/fig_strategic.pdf    (and figs/preview/fig_strategic.png)
  - figs/fig_thermo.pdf       (and figs/preview/fig_thermo.png)
  - figs/fig_toy.pdf          (and figs/preview/fig_toy.png)
  - results/verification_report.txt
  - results/summary.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linprog
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

# ---------------------------------------------------------------------------
# Color palette matching manuscript.tex
# ---------------------------------------------------------------------------
MBLUE = "#2E6A9E"
MRED = "#B5403A"
MOCHRE = "#C9922E"
MTEAL = "#1E7F74"
MPURPLE = "#6D4C9A"
MINK = "#1F2328"
MMUTED = "#6B7280"
MLIGHT = "#E5E7EB"

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figs"
PREVIEW_DIR = FIG_DIR / "preview"
RES_DIR = BASE_DIR / "results"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.labelsize": 9.2,
            "axes.edgecolor": MINK,
            "axes.linewidth": 0.85,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.color": MINK,
            "ytick.color": MINK,
            "text.color": MINK,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D1D5DB",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def despine(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle=":", linewidth=0.55, color="#D1D5DB", alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.03) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color=MINK,
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=260)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Running example stoichiometric model (Table 1 of manuscript.tex)
# ---------------------------------------------------------------------------
METABOLITES: List[str] = [
    "G_e", "D_e", "A_e",
    "G_1", "Y_1", "D_1", "A_1",
    "D_2", "Y_2", "A_2", "G_2",
]

REACTIONS: List[str] = [
    "e_G",
    "d_G", "d_D", "d_A",
    "t_1G", "r_1", "t_1D", "bio_1",
    "t_2D", "r_2", "r_3", "bio_2",
    "c_1", "c_2", "c_3", "c_4", "c_5", "c_6",
]

CANDIDATES: List[str] = ["c_1", "c_2", "c_3", "c_4", "c_5", "c_6"]
U_G = 1.0
EPS = np.array([0.1, 0.1])


def build_stoichiometry(y_c6: float = 1.0) -> np.ndarray:
    m_idx = {m: i for i, m in enumerate(METABOLITES)}
    r_idx = {r: j for j, r in enumerate(REACTIONS)}
    N = np.zeros((len(METABOLITES), len(REACTIONS)), dtype=float)

    def add_rxn(name: str, stoich: Dict[str, float]) -> None:
        j = r_idx[name]
        for met, coeff in stoich.items():
            N[m_idx[met], j] = coeff

    add_rxn("e_G", {"G_e": 1.0})
    add_rxn("d_G", {"G_e": -1.0})
    add_rxn("d_D", {"D_e": -1.0})
    add_rxn("d_A", {"A_e": -1.0})

    add_rxn("t_1G", {"G_e": -1.0, "G_1": 1.0})
    add_rxn("r_1", {"G_1": -2.0, "Y_1": 1.0, "D_1": 2.0})
    add_rxn("t_1D", {"D_1": -1.0, "D_e": 1.0})
    add_rxn("bio_1", {"Y_1": -1.0, "A_1": -1.0})

    add_rxn("t_2D", {"D_e": -1.0, "D_2": 1.0})
    add_rxn("r_2", {"D_2": -1.0, "Y_2": 1.0})
    add_rxn("r_3", {"Y_2": -1.0, "A_2": 1.0})
    add_rxn("bio_2", {"Y_2": -1.0})

    add_rxn("c_1", {"Y_1": -1.0, "A_1": 1.0})
    add_rxn("c_2", {"A_e": -1.0, "A_1": 1.0})
    add_rxn("c_3", {"A_2": -1.0, "A_e": 1.0})
    add_rxn("c_4", {"G_e": -1.0, "G_2": 1.0})
    add_rxn("c_5", {"G_2": -1.0, "Y_2": 1.0})
    add_rxn("c_6", {"G_1": -1.0, "Y_1": y_c6})
    return N


# ---------------------------------------------------------------------------
# 2. Section 3: Feasibility oracle, duality, essentiality, size bounds & census
# ---------------------------------------------------------------------------
def solve_community_lp(
    N: np.ndarray,
    closed: Set[str],
    obj: np.ndarray | None = None,
    eps: np.ndarray = EPS,
    u_g: float = U_G,
) -> Tuple[bool, np.ndarray | None, float]:
    n_r = len(REACTIONS)
    c_vec = np.zeros(n_r) if obj is None else obj

    bounds = []
    for r in REACTIONS:
        lo, hi = 0.0, None
        if r == "e_G":
            hi = u_g
        elif r == "bio_1":
            lo = eps[0]
        elif r == "bio_2":
            lo = eps[1]
        if r in closed:
            hi = 0.0
        bounds.append((lo, hi))

    res = linprog(c_vec, A_eq=N, b_eq=np.zeros(N.shape[0]), bounds=bounds, method="highs")
    if res.success:
        return True, res.x, float(res.fun)
    return False, None, float("nan")


def minimal_sets(family: List[Set[str]]) -> List[Set[str]]:
    sorted_fam = sorted(family, key=lambda s: (len(s), sorted(s)))
    mins: List[Set[str]] = []
    for s in sorted_fam:
        if not any(m.issubset(s) for m in mins):
            mins.append(s)
    return mins


def transversals(clutter: List[Set[str]], universe: Sequence[str]) -> List[Set[str]]:
    hits = []
    for r in range(len(universe) + 1):
        for comb in itertools.combinations(universe, r):
            cand = set(comb)
            if all(cand.intersection(edge) for edge in clutter):
                hits.append(cand)
    return minimal_sets(hits)


def verify_section_3(N: np.ndarray) -> Dict:
    blocking_all: List[Set[str]] = []
    gapfills_all: List[Set[str]] = []
    cand_set = set(CANDIDATES)

    for r in range(len(CANDIDATES) + 1):
        for comb in itertools.combinations(CANDIDATES, r):
            J = set(comb)
            feasible, _, _ = solve_community_lp(N, closed=J)
            if not feasible:
                blocking_all.append(J)
            else:
                gapfills_all.append(cand_set - J)

    B_min = minimal_sets(blocking_all)
    G_min = minimal_sets(gapfills_all)
    tr_B = transversals(B_min, CANDIDATES)
    tr_G = transversals(G_min, CANDIDATES)

    r_idx = {r: j for j, r in enumerate(REACTIONS)}
    essentiality: Dict[str, Dict[str, float]] = {}
    caratheodory: Dict[str, Dict] = {}
    for G in G_min:
        key = ",".join(sorted(G))
        essentiality[key] = {}
        closed = cand_set - G
        for c in sorted(G):
            obj = np.zeros(len(REACTIONS))
            obj[r_idx[c]] = 1.0
            ok, _, val = solve_community_lp(N, closed=closed, obj=obj)
            assert ok and val > 1e-9
            essentiality[key][c] = round(val, 6)

        obj_v = np.zeros(len(REACTIONS))
        obj_v[r_idx["bio_1"]] = -1.0
        obj_v[r_idx["bio_2"]] = -1.0
        ok, v_vert, _ = solve_community_lp(N, closed=closed, obj=obj_v)
        assert ok and v_vert is not None
        supp = {REACTIONS[j] for j, val in enumerate(v_vert) if val > 1e-9}
        sigma_native = supp - G - {"e_G", "bio_1", "bio_2"}
        caratheodory[key] = {
            "|G|": len(G),
            "rank_N": int(np.linalg.matrix_rank(N)),
            "|Sigma|": len(sigma_native),
            "Sigma": sorted(sigma_native),
            "bound_rank_minus_Sigma": int(np.linalg.matrix_rank(N)) - len(sigma_native),
        }

    return {
        "rank_N": int(np.linalg.matrix_rank(N)),
        "B": [sorted(b) for b in B_min],
        "G": [sorted(g) for g in G_min],
        "duality_G_eq_TrB": sorted(map(sorted, G_min)) == sorted(map(sorted, tr_B)),
        "duality_B_eq_TrG": sorted(map(sorted, B_min)) == sorted(map(sorted, tr_G)),
        "essentiality_min_flux": essentiality,
        "caratheodory_vertex_check": caratheodory,
    }


# ---------------------------------------------------------------------------
# 3. Section 4: Alternative polyhedron Q and vertex price certificates
# ---------------------------------------------------------------------------
def solve_certificate_vertex(N: np.ndarray, B: Set[str]) -> Dict:
    n_m, n_r = N.shape
    r_idx = {r: j for j, r in enumerate(REACTIONS)}
    n_pi, n_lam, n_beta, n_w = n_m, 2, 1, len(CANDIDATES)
    n_var = n_pi + n_lam + n_beta + n_w

    off_lam = n_pi
    off_beta = off_lam + n_lam
    off_w = off_beta + n_beta

    A_ub_rows = []
    b_ub_rows = []
    Gamma = np.zeros((n_r, 2))
    Gamma[r_idx["bio_1"], 0] = 1.0
    Gamma[r_idx["bio_2"], 1] = 1.0

    for j, rxn in enumerate(REACTIONS):
        row = np.zeros(n_var)
        row[:n_pi] = N[:, j]
        row[off_lam : off_lam + n_lam] = Gamma[j, :]
        if rxn == "e_G":
            row[off_beta] = -1.0
        elif rxn in CANDIDATES:
            c_i = CANDIDATES.index(rxn)
            row[off_w + c_i] = -1.0
        A_ub_rows.append(row)
        b_ub_rows.append(0.0)

    A_eq = np.zeros((1, n_var))
    A_eq[0, off_beta] = U_G
    A_eq[0, off_lam : off_lam + n_lam] = -EPS
    b_eq = np.array([-1.0])

    bounds = [(None, None)] * n_pi + [(0.0, None)] * n_lam + [(0.0, None)] * n_beta
    for c in CANDIDATES:
        bounds.append((0.0, None) if c in B else (0.0, 0.0))

    obj = np.zeros(n_var)
    obj[off_w : off_w + n_w] = 1.0
    obj[off_lam : off_lam + n_lam] = 1e-4
    obj[off_beta] = 1e-4

    res = linprog(
        obj,
        A_ub=np.array(A_ub_rows),
        b_ub=np.array(b_ub_rows),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    assert res.success
    q = res.x
    pi = q[:n_pi]
    lam = q[off_lam : off_lam + n_lam]
    beta = q[off_beta : off_beta + n_beta]
    w = q[off_w : off_w + n_w]
    phi = N.T @ pi + Gamma @ lam

    phi_all = {r: round(float(phi[j]), 6) for j, r in enumerate(REACTIONS)}
    phi_cand = {c: float(phi[r_idx[c]]) for c in CANDIDATES}
    w_cand = {c: float(w[i]) for i, c in enumerate(CANDIDATES)}
    assert sorted(c for c, v in phi_cand.items() if v > 1e-7) == sorted(B)

    return {
        "B": sorted(B),
        "pi": {m: round(float(pi[i]), 6) for i, m in enumerate(METABOLITES)},
        "lambda": [round(float(x), 6) for x in lam],
        "beta_G": round(float(beta[0]), 6),
        "w": {c: round(v, 6) for c, v in w_cand.items()},
        "phi_all": phi_all,
        "phi_cand": {c: round(v, 6) for c, v in phi_cand.items()},
        "w_equals_phi_pos": all(abs(w_cand[c] - max(0.0, phi_cand[c])) < 1e-7 for c in CANDIDATES),
        "normalisation": round(float(U_G * beta[0] - EPS @ lam), 6),
    }


# ---------------------------------------------------------------------------
# 4. Section 5: Autarky, gains-from-trade, and full 64-subset layer census
# ---------------------------------------------------------------------------
def build_autarky_system() -> Tuple[np.ndarray, List[str], List[str]]:
    mets_aut = [
        "G_e1", "D_e1", "A_e1", "G_1", "Y_1", "D_1", "A_1",
        "G_e2", "D_e2", "A_e2", "D_2", "Y_2", "A_2", "G_2",
    ]
    rxns_aut = [
        "e_G1", "d_G1", "d_D1", "d_A1",
        "t_1G", "r_1", "t_1D", "bio_1", "c_1", "c_2", "c_6",
        "e_G2", "d_G2", "d_D2", "d_A2",
        "t_2D", "r_2", "r_3", "bio_2", "c_3", "c_4", "c_5",
    ]
    m_i = {m: i for i, m in enumerate(mets_aut)}
    r_i = {r: j for j, r in enumerate(rxns_aut)}
    N_aut = np.zeros((len(mets_aut), len(rxns_aut)))

    def add(rxn: str, st: Dict[str, float]) -> None:
        j = r_i[rxn]
        for m, val in st.items():
            N_aut[m_i[m], j] = val

    add("e_G1", {"G_e1": 1.0})
    add("d_G1", {"G_e1": -1.0})
    add("d_D1", {"D_e1": -1.0})
    add("d_A1", {"A_e1": -1.0})
    add("t_1G", {"G_e1": -1.0, "G_1": 1.0})
    add("r_1", {"G_1": -2.0, "Y_1": 1.0, "D_1": 2.0})
    add("t_1D", {"D_1": -1.0, "D_e1": 1.0})
    add("bio_1", {"Y_1": -1.0, "A_1": -1.0})
    add("c_1", {"Y_1": -1.0, "A_1": 1.0})
    add("c_2", {"A_e1": -1.0, "A_1": 1.0})
    add("c_6", {"G_1": -1.0, "Y_1": 1.0})

    add("e_G2", {"G_e2": 1.0})
    add("d_G2", {"G_e2": -1.0})
    add("d_D2", {"D_e2": -1.0})
    add("d_A2", {"A_e2": -1.0})
    add("t_2D", {"D_e2": -1.0, "D_2": 1.0})
    add("r_2", {"D_2": -1.0, "Y_2": 1.0})
    add("r_3", {"Y_2": -1.0, "A_2": 1.0})
    add("bio_2", {"Y_2": -1.0})
    add("c_3", {"A_2": -1.0, "A_e2": 1.0})
    add("c_4", {"G_e2": -1.0, "G_2": 1.0})
    add("c_5", {"G_2": -1.0, "Y_2": 1.0})
    return N_aut, mets_aut, rxns_aut


def test_autarky_and_trade(G: Set[str]) -> Dict:
    N_aut, mets_aut, rxns_aut = build_autarky_system()
    r_i = {r: j for j, r in enumerate(rxns_aut)}
    closed = set(CANDIDATES) - G

    A_ub = np.zeros((1, len(rxns_aut)))
    A_ub[0, r_i["e_G1"]] = 1.0
    A_ub[0, r_i["e_G2"]] = 1.0
    b_ub = np.array([U_G])

    bounds = []
    for r in rxns_aut:
        lo, hi = 0.0, None
        if r == "bio_1":
            lo = EPS[0]
        elif r == "bio_2":
            lo = EPS[1]
        if r in closed:
            hi = 0.0
        bounds.append((lo, hi))

    res = linprog(
        np.zeros(len(rxns_aut)),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=N_aut,
        b_eq=np.zeros(len(mets_aut)),
        bounds=bounds,
        method="highs",
    )
    autarkic = bool(res.success)
    out: Dict = {"G": sorted(G), "autarkic": autarkic, "necessary_dependency": not autarkic}

    if not autarkic:
        n_m = len(mets_aut)
        n_v = n_m + 3
        off_lam = n_m
        off_beta = n_m + 2

        rows, rhs = [], []
        for j, r in enumerate(rxns_aut):
            if r in closed:
                continue
            row = np.zeros(n_v)
            row[:n_m] = N_aut[:, j]
            if r == "bio_1":
                row[off_lam] = 1.0
            elif r == "bio_2":
                row[off_lam + 1] = 1.0
            elif r in ("e_G1", "e_G2"):
                row[off_beta] = -1.0
            rows.append(row)
            rhs.append(0.0)

        A_eq_d = np.zeros((1, n_v))
        A_eq_d[0, off_beta] = U_G
        A_eq_d[0, off_lam] = -EPS[0]
        A_eq_d[0, off_lam + 1] = -EPS[1]
        b_eq_d = np.array([-1.0])

        obj_d = np.zeros(n_v)
        obj_d[off_beta] = 1.0
        obj_d[off_lam : off_lam + 2] = 1e-2
        bnds_d = [(None, None)] * n_m + [(0.0, None), (0.0, None), (0.0, None)]
        res_d = linprog(
            obj_d,
            A_ub=np.array(rows),
            b_ub=np.array(rhs),
            A_eq=A_eq_d,
            b_eq=b_eq_d,
            bounds=bnds_d,
            method="highs",
        )
        assert res_d.success
        pi_a = res_d.x[:n_m]
        lam_a = res_d.x[off_lam : off_lam + 2]
        beta_a = float(res_d.x[off_beta])
        pi_dict = {m: round(float(pi_a[i]), 4) for i, m in enumerate(mets_aut)}
        # Compute reaction profits for every reaction in block 1 and block 2
        phi_aut: Dict[str, float] = {}
        for j, r in enumerate(rxns_aut):
            val = float(N_aut[:, j] @ pi_a)
            if r == "bio_1":
                val += float(lam_a[0])
            elif r == "bio_2":
                val += float(lam_a[1])
            phi_aut[r] = round(val, 4)

        out["trade_certificate"] = {
            "pi_all": pi_dict,
            "phi_aut": phi_aut,
            "pool_prices_sp1": {k: pi_dict[k] for k in ("G_e1", "D_e1", "A_e1")},
            "pool_prices_sp2": {k: pi_dict[k] for k in ("G_e2", "D_e2", "A_e2")},
            "lambda": [round(float(x), 4) for x in lam_a],
            "beta_G": round(beta_a, 4),
            "gap": round(float(U_G * beta_a - EPS @ lam_a), 4),
        }
    return out


def compute_subset_census(N: np.ndarray, theta_G: Tuple[float, float] = (0.5, 0.5)) -> Dict:
    """
    Classify all 2^6 = 64 candidate subsets G <= C by cardinality |G| into:
      - blocked:            not a cooperative gap-fill
      - unstable_mut:       cooperative gap-fill, collapses (mutualism, no c_1)
      - unstable_braess:    cooperative gap-fill, collapses (Braess via c_6)
      - dep_stable:         necessarily dependent & strategically stable
      - autarkic_stable:    autarkic & strategically stable
    Verified directly via LP best-response computation under symmetric glycerol
    rationing theta_G = (0.5, 0.5), theta_{2,D}=1, theta_{1,A}=1.
    """
    cand_set = set(CANDIDATES)
    cats = ["blocked", "unstable_mut", "unstable_braess", "dep_stable", "autarkic_stable"]
    counts = {k: [0] * 7 for k in cats}

    for r in range(7):
        for comb in itertools.combinations(CANDIDATES, r):
            G = set(comb)
            closed = cand_set - G
            coop_ok, _, _ = solve_community_lp(N, closed=closed)
            if not coop_ok:
                counts["blocked"][r] += 1
                continue

            aut_ok = test_autarky_and_trade(G)["autarkic"]
            # Check rationed Nash equilibrium under theta_G = (0.5, 0.5):
            # Species 2 never exports A in any best response (sigma_{2,A}=0),
            # so species 1 solves its own LP with G_1 cap = theta_G[0]*U_G and A_e=0.
            u1_g, u2_g = theta_G[0] * U_G, theta_G[1] * U_G
            # Species 1 LP: [t_1G, r_1, t_1D, bio_1, c_1, c_6]
            A1 = np.array([
                [1.0, -2.0, 0.0, 0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0, -1.0, -1.0, 1.0],
                [0.0, 2.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
            ])
            b1_bnds = [
                (0.0, u1_g), (0.0, 10.0), (0.0, 10.0), (0.0, 10.0),
                (0.0, 10.0 if "c_1" in G else 0.0),
                (0.0, 10.0 if "c_6" in G else 0.0),
            ]
            res1 = linprog(np.array([0, 0, 0, -1.0, 0, 0]), A_eq=A1, b_eq=np.zeros(4), bounds=b1_bnds, method="highs")
            v1_bio = float(-res1.fun)
            # Max DHA export on Opt_1
            res1_d = linprog(
                np.array([0, 0, -1.0, 0, 0, 0]),
                A_ub=np.array([[0, 0, 0, -1.0, 0, 0]]),
                b_ub=np.array([-(v1_bio - 1e-10)]),
                A_eq=A1,
                b_eq=np.zeros(4),
                bounds=b1_bnds,
                method="highs",
            )
            dha_exp = float(-res1_d.fun)

            # Species 2 LP: [t_2D, r_2, bio_2, c_4, c_5]
            A2 = np.array([
                [1.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0, -1.0],
            ])
            b2_bnds = [
                (0.0, dha_exp), (0.0, 10.0), (0.0, 10.0),
                (0.0, u2_g if "c_4" in G else 0.0),
                (0.0, 10.0 if "c_5" in G else 0.0),
            ]
            res2 = linprog(np.array([0, 0, -1.0, 0, 0]), A_eq=A2, b_eq=np.zeros(3), bounds=b2_bnds, method="highs")
            v2_bio = float(-res2.fun)

            strat_ok = (v1_bio >= EPS[0] - 1e-9) and (v2_bio >= EPS[1] - 1e-9)
            if not strat_ok:
                if "c_1" not in G:
                    counts["unstable_mut"][r] += 1
                else:
                    counts["unstable_braess"][r] += 1
            elif aut_ok:
                counts["autarkic_stable"][r] += 1
            else:
                counts["dep_stable"][r] += 1

    return counts


# ---------------------------------------------------------------------------
# 5. Section 6: Cooperative frontiers & commensal yield sweep
# ---------------------------------------------------------------------------
def cooperative_frontier(N: np.ndarray, open_cands: Set[str], n_pts: int = 120) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact upper and lower envelopes of v_{bio_2} for fixed v_{bio_1} in K(G)."""
    closed = set(CANDIDATES) - open_cands
    r_idx = {r: j for j, r in enumerate(REACTIONS)}

    obj1 = np.zeros(len(REACTIONS))
    obj1[r_idx["bio_1"]] = -1.0
    ok, _, val1 = solve_community_lp(N, closed=closed, obj=obj1, eps=np.array([0.0, 0.0]))
    assert ok
    b1_max = -val1

    b1_grid = np.linspace(0.0, b1_max, n_pts)
    b2_max = np.zeros_like(b1_grid)
    b2_min = np.zeros_like(b1_grid)

    def solve_fixed_b1(b1: float, sign: float) -> float:
        obj = np.zeros(len(REACTIONS))
        obj[r_idx["bio_2"]] = sign
        bounds = []
        for r in REACTIONS:
            lo, hi = 0.0, None
            if r == "e_G":
                hi = U_G
            elif r == "bio_1":
                lo, hi = b1, b1
            if r in closed:
                hi = 0.0
            bounds.append((lo, hi))
        res = linprog(obj, A_eq=N, b_eq=np.zeros(N.shape[0]), bounds=bounds, method="highs")
        return float(sign * res.fun) if res.success else 0.0

    for idx, b1 in enumerate(b1_grid):
        b2_max[idx] = solve_fixed_b1(float(b1), -1.0)
        b2_min[idx] = solve_fixed_b1(float(b1), 1.0)
    return b1_grid, b2_min, b2_max


def commensal_analysis(y_c6: float, u_cap: float = 10.0) -> Dict:
    A_eq1 = np.array([
        [1.0, -2.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, -1.0, -1.0, y_c6],
        [0.0, 2.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    ])
    b_eq1 = np.zeros(4)
    bnds1 = [(0.0, U_G)] + [(0.0, u_cap)] * 5

    res1 = linprog(np.array([0, 0, 0, -1.0, 0, 0]), A_eq=A_eq1, b_eq=b_eq1, bounds=bnds1, method="highs")
    assert res1.success
    V1 = float(-res1.fun)

    A_ub_opt = np.array([[0.0, 0.0, 0.0, -1.0, 0.0, 0.0]])
    b_ub_opt = np.array([-(V1 - 1e-10)])

    res_opt = linprog(
        np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
        A_ub=A_ub_opt, b_ub=b_ub_opt, A_eq=A_eq1, b_eq=b_eq1, bounds=bnds1, method="highs",
    )
    W_opt = float(-res_opt.fun)

    res_pes = linprog(
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        A_ub=A_ub_opt, b_ub=b_ub_opt, A_eq=A_eq1, b_eq=b_eq1, bounds=bnds1, method="highs",
    )
    W_min = float(res_pes.fun)

    return {
        "y_c6": y_c6,
        "V1_star": V1,
        "W_optimistic": W_opt,
        "W_pessimistic": W_min,
        "optimistically_compatible": bool((V1 >= EPS[0] - 1e-9) and (W_opt >= EPS[1] - 1e-9)),
        "pessimistically_compatible": bool((V1 >= EPS[0] - 1e-9) and (W_min >= EPS[1] - 1e-9)),
    }


# ---------------------------------------------------------------------------
# 6. Section 7: Syntrophic DHA window & static vs. adaptive robust MDF
# ---------------------------------------------------------------------------
RT = 8.314462618e-3 * 298.15


def syntrophic_window_data() -> Dict:
    dGo_p = -2.0
    dGo_q = 5.0
    rho_p = np.log(10.0)
    rho_q = np.log(1e-3)

    L = dGo_q / RT + rho_q
    U = -dGo_p / RT - rho_p
    h_niche = np.log(0.100)
    l_niche = np.log(1e-4)

    xi_mid = 0.5 * (L + U)
    xi_star = float(np.clip(xi_mid, l_niche, h_niche))
    margin_star = float(min(-(dGo_p + RT * (xi_star + rho_p)), -(dGo_q + RT * (-xi_star + rho_q))))

    return {
        "dGo_p": dGo_p,
        "dGo_q": dGo_q,
        "rho_p": float(rho_p),
        "rho_q": float(rho_q),
        "L_mM": round(float(np.exp(L) * 1e3), 2),
        "U_mM": round(float(np.exp(U) * 1e3), 2),
        "niche_max_mM": 100.0,
        "opt_DHA_mM": round(float(np.exp(xi_star) * 1e3), 2),
        "opt_margin_kJ_mol": round(margin_star, 3),
        "L_log": float(L),
        "U_log": float(U),
        "l_niche": float(l_niche),
        "h_niche": float(h_niche),
    }


def solve_mdf(N_S: np.ndarray, dGo_S: np.ndarray, xi_lo: np.ndarray, xi_hi: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    n_m, n_s = N_S.shape
    c = np.zeros(1 + n_m)
    c[0] = -1.0
    A_ub = np.zeros((n_s, 1 + n_m))
    A_ub[:, 0] = 1.0
    A_ub[:, 1:] = RT * N_S.T
    b_ub = -dGo_S
    bounds = [(None, None)] + [(float(lo), float(hi)) for lo, hi in zip(xi_lo, xi_hi)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success
    B_star = float(res.x[0])
    xi_star = res.x[1:]
    alpha = np.maximum(-res.ineqlin.marginals, 0.0)
    if alpha.sum() > 0:
        alpha = alpha / alpha.sum()
    return B_star, xi_star, alpha


def dha_pathway_robustness() -> Dict:
    z = np.array([0.0, -4.0, -2.0, -3.0, -2.0, -1.0])
    N_S = np.array([
        [-1.0,  0.0,  0.0],
        [-1.0,  0.0,  1.0],
        [ 1.0, -1.0,  0.0],
        [ 1.0,  0.0, -1.0],
        [ 0.0,  1.0, -1.0],
        [ 0.0,  0.0,  1.0],
    ])
    dGo = np.array([-14.0, 7.5, -10.0])
    xi_lo = np.log(np.array([1e-6, 1e-3, 1e-6, 1e-4, 1e-6, 1e-6]))
    xi_hi = np.log(np.array([5e-2, 1e-2, 1e-2, 1e-3, 1e-2, 1e-2]))

    nom_mdf, _, nom_alpha = solve_mdf(N_S, dGo, xi_lo, xi_hi)
    box_coeff = np.sum(np.abs(N_S) * (z[:, None] ** 2), axis=0)
    Delta = np.sum(N_S * (z[:, None] ** 2), axis=0)

    s_grid = np.linspace(0.0, 0.35, 141)
    mdf_box_static = np.zeros_like(s_grid)
    mdf_box_adapt = np.zeros_like(s_grid)
    mdf_str_static = np.zeros_like(s_grid)
    mdf_str_adapt = np.zeros_like(s_grid)
    alphas_box_static = np.zeros((len(s_grid), 3))

    charged_idx = [i for i, zi in enumerate(z) if zi != 0.0]
    signs_list = list(itertools.product([-1.0, 1.0], repeat=len(charged_idx)))

    for k, s in enumerate(s_grid):
        eta = (z ** 2) * s

        val_bs, _, al_bs = solve_mdf(N_S, dGo + RT * s * box_coeff, xi_lo, xi_hi)
        mdf_box_static[k] = val_bs
        alphas_box_static[k] = al_bs

        val_ss, _, _ = solve_mdf(N_S, dGo + RT * s * np.abs(Delta), xi_lo, xi_hi)
        mdf_str_static[k] = val_ss

        val_sa_lo, _, _ = solve_mdf(N_S, dGo - RT * s * Delta, xi_lo, xi_hi)
        val_sa_hi, _, _ = solve_mdf(N_S, dGo + RT * s * Delta, xi_lo, xi_hi)
        mdf_str_adapt[k] = min(val_sa_lo, val_sa_hi)

        best_worst = np.inf
        for signs in signs_list:
            ln_g = np.zeros(6)
            for idx_m, sg in zip(charged_idx, signs):
                ln_g[idx_m] = sg * eta[idx_m]
            val_v, _, _ = solve_mdf(N_S, dGo + RT * (N_S.T @ ln_g), xi_lo, xi_hi)
            if val_v < best_worst:
                best_worst = val_v
        mdf_box_adapt[k] = best_worst

    kink_idx = int(np.argmax(alphas_box_static[:, 0] > 1e-3))
    s_kink = float(s_grid[kink_idx])
    zero_idx = int(np.argmax(mdf_box_static <= 0.0))
    s_zero_static = float(
        np.interp(0.0, [mdf_box_static[zero_idx], mdf_box_static[zero_idx - 1]], [s_grid[zero_idx], s_grid[zero_idx - 1]])
    )
    zero_ad = int(np.argmax(mdf_box_adapt <= 0.0))
    s_zero_adapt = float(
        np.interp(0.0, [mdf_box_adapt[zero_ad], mdf_box_adapt[zero_ad - 1]], [s_grid[zero_ad], s_grid[zero_ad - 1]])
    )

    return {
        "nominal_MDF_kJ_mol": round(nom_mdf, 3),
        "nominal_bottleneck_weights": [round(float(x), 4) for x in nom_alpha],
        "box_penalties_per_RTs": [int(x) for x in box_coeff],
        "structured_penalties_per_RTs": [int(abs(x)) for x in Delta],
        "s_kink_static_box": round(s_kink, 4),
        "post_kink_weights": [round(float(x), 4) for x in alphas_box_static[min(kink_idx + 5, len(s_grid) - 1)]],
        "s_zero_static_box": round(s_zero_static, 4),
        "s_zero_adapt_box": round(s_zero_adapt, 4),
        "mdf_box_adapt_at_s035": round(float(mdf_box_adapt[-1]), 3),
        "mdf_str_static_at_s035": round(float(mdf_str_static[-1]), 3),
        "mdf_str_adapt_at_s035": round(float(mdf_str_adapt[-1]), 3),
        "s_grid": s_grid,
        "mdf_box_static": mdf_box_static,
        "mdf_box_adapt": mdf_box_adapt,
        "mdf_str_static": mdf_str_static,
        "mdf_str_adapt": mdf_str_adapt,
        "alphas_box_static": alphas_box_static,
    }


# ---------------------------------------------------------------------------
# 7. High-information, zero-title Figures
# ---------------------------------------------------------------------------
def plot_fig_hypergraphs(census: Dict) -> None:
    """
    Fig 3:
      A: Dual hypergraphs B and G = Tr(B) shown with explicit hitting-set structure.
      B: Full census of all 2^6 = 64 candidate subsets G <= C by cardinality |G|,
         resolved across stoichiometric, autarkic, and strategic layers.
    """
    fig = plt.figure(figsize=(10.4, 4.1))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.25], wspace=0.22, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel A: Compact dual hypergraphs B (top) <-> G = Tr(B) (bottom) ----
    ax1.set_xlim(-0.04, 1.04)
    ax1.set_ylim(-0.04, 1.02)
    ax1.axis("off")
    add_panel_label(ax1, "A", x=-0.02, y=1.01)

    # Top half: Minimal blocking sets B
    top_box = FancyBboxPatch(
        (0.0, 0.54), 1.0, 0.44,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor="#FBFBFD", edgecolor="#D1D5DB", linewidth=0.9, zorder=0,
    )
    bot_box = FancyBboxPatch(
        (0.0, 0.00), 1.0, 0.44,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor="#FBFBFD", edgecolor="#D1D5DB", linewidth=0.9, zorder=0,
    )
    ax1.add_patch(top_box)
    ax1.add_patch(bot_box)

    ax1.text(0.03, 0.94, r"$\mathcal{B}$ (minimal obstructions)", fontsize=8.6, fontweight="bold", color=MRED, va="top")
    ax1.text(0.03, 0.40, r"$\mathcal{G} = \operatorname{Tr}(\mathcal{B})$ (completions)", fontsize=8.6, fontweight="bold", color=MBLUE, va="top")

    # Duality double arrow between boxes
    ax1.annotate(
        "", xy=(0.50, 0.445), xytext=(0.50, 0.535),
        arrowprops=dict(arrowstyle="<->", color=MINK, lw=1.3),
    )
    ax1.text(0.53, 0.49, r"$\operatorname{Tr} \circ \operatorname{Tr} = \mathrm{id}$", fontsize=8.0, color=MINK, va="center")

    # Nodes inside top box (B)
    pos_top = {"c_1": (0.16, 0.72), "c_2": (0.44, 0.83), "c_3": (0.44, 0.62), "c_4": (0.74, 0.82), "c_5": (0.87, 0.72), "c_6": (0.74, 0.62)}
    for p1, p2, col, lab, lpos in [
        (pos_top["c_1"], pos_top["c_2"], MRED, r"$B_1=\{c_1,c_2\}$", (0.28, 0.86)),
        (pos_top["c_1"], pos_top["c_3"], MOCHRE, r"$B_2=\{c_1,c_3\}$", (0.28, 0.58)),
    ]:
        ax1.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, lw=19, solid_capstyle="round", alpha=0.18, zorder=1)
        ax1.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, lw=1.6, zorder=2)
        ax1.text(lpos[0], lpos[1], lab, fontsize=7.9, fontweight="bold", color=col, ha="center")

    # Nodes inside bottom box (G)
    pos_bot = {"c_1": (0.16, 0.19), "c_2": (0.44, 0.29), "c_3": (0.44, 0.09), "c_4": (0.74, 0.28), "c_5": (0.87, 0.19), "c_6": (0.74, 0.09)}
    h1 = Circle(pos_bot["c_1"], 0.088, facecolor=MBLUE, edgecolor=MBLUE, alpha=0.16, lw=1.5, zorder=1)
    h1e = Circle(pos_bot["c_1"], 0.088, facecolor="none", edgecolor=MBLUE, lw=1.5, zorder=2)
    ax1.add_patch(h1)
    ax1.add_patch(h1e)
    ax1.text(0.16, 0.305, r"$G_1=\{c_1\}$", fontsize=7.9, fontweight="bold", color=MBLUE, ha="center")
    ax1.text(0.16, 0.055, "commensal", fontsize=7.2, color=MBLUE, ha="center")

    p2, p3 = pos_bot["c_2"], pos_bot["c_3"]
    ax1.plot([p2[0], p3[0]], [p2[1], p3[1]], color=MTEAL, lw=19, solid_capstyle="round", alpha=0.18, zorder=1)
    ax1.plot([p2[0], p3[0]], [p2[1], p3[1]], color=MTEAL, lw=1.6, zorder=2)
    ax1.text(0.57, 0.19, r"$G_2=\{c_2,c_3\}$" + "\nmutualistic", fontsize=7.6, fontweight="bold", color=MTEAL, ha="center", va="center")

    active = {"c_1", "c_2", "c_3"}
    for pos_map in (pos_top, pos_bot):
        for idx_c, c in enumerate(CANDIDATES, start=1):
            x, y = pos_map[c]
            is_act = c in active
            circ = Circle(
                (x, y), 0.048,
                facecolor="white" if is_act else "#F3F4F6",
                edgecolor=MINK if is_act else "#9CA3AF",
                lw=1.2 if is_act else 0.85, zorder=5,
            )
            ax1.add_patch(circ)
            ax1.text(x, y, rf"$c_{idx_c}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=MINK if is_act else MMUTED, zorder=6)

    ax1.text(0.83, 0.90, "not in any $B$", fontsize=7.2, color=MMUTED, ha="center", style="italic")
    ax1.text(0.83, 0.36, "not in any $G$", fontsize=7.2, color=MMUTED, ha="center", style="italic")

    # ---- Panel B: Exact 64-subset census across layers ----
    sizes = np.arange(7)
    arr_aut = np.array(census["autarkic_stable"])
    arr_dep = np.array(census["dep_stable"])
    arr_br = np.array(census["unstable_braess"])
    arr_mut = np.array(census["unstable_mut"])
    arr_blk = np.array(census["blocked"])
    totals = arr_aut + arr_dep + arr_br + arr_mut + arr_blk

    w = 0.62
    b0 = np.zeros(7)
    ax2.bar(sizes, arr_dep, width=w, bottom=b0, color=MBLUE, alpha=0.92, label=r"Dependent, strategically stable ($12$)")
    b1 = b0 + arr_dep
    ax2.bar(sizes, arr_aut, width=w, bottom=b1, color=MTEAL, alpha=0.88, label=r"Autarkic, strategically stable ($8$)")
    b2 = b1 + arr_aut
    ax2.bar(sizes, arr_br, width=w, bottom=b2, color=MRED, alpha=0.86, label=r"Cooperative, Braess collapse via $c_6$ ($12$)")
    b3 = b2 + arr_br
    ax2.bar(sizes, arr_mut, width=w, bottom=b3, color=MOCHRE, alpha=0.86, label=r"Cooperative, mutualism unstable ($8$)")
    b4 = b3 + arr_mut
    ax2.bar(sizes, arr_blk, width=w, bottom=b4, color="#D1D5DB", edgecolor="#9CA3AF", lw=0.6, label=r"Blocked by $\mathcal{B}$ ($24$)")

    # Overlay cooperative feasibility fraction curve on twin y-axis
    ax2_r = ax2.twinx()
    coop_frac = (totals - arr_blk) / totals
    strat_frac = (arr_dep + arr_aut) / totals
    ax2_r.plot(sizes, coop_frac * 100, color=MINK, marker="o", ms=4.5, lw=1.5, linestyle="-", label="Cooperative feasible (%)")
    ax2_r.plot(sizes, strat_frac * 100, color=MRED, marker="s", ms=4.5, lw=1.5, linestyle="--", label="Strategically viable (%)")
    ax2_r.set_ylabel("Viable share of subsets (%)", color=MINK)
    ax2_r.set_ylim(-4, 114)
    ax2_r.spines["top"].set_visible(False)

    # Annotate key subsets on top of bars
    ax2.annotate(r"$\{c_1\}$", xy=(1, 1.0), xytext=(0.45, 9.0), fontsize=7.8, color=MBLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=MBLUE, lw=0.85))
    ax2.annotate(r"$\{c_1,c_4,c_5\}$" + "\n(indiv.)", xy=(3, 5.5), xytext=(4.35, 16.5), fontsize=7.6, color=MTEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=MTEAL, lw=0.85))

    ax2.set_xticks(sizes)
    ax2.set_xticklabels([f"{k}\n({totals[k]})" for k in sizes])
    ax2.set_xlabel(r"Candidate subset size $|G|$ (total $\binom{6}{|G|}$)")
    ax2.set_ylabel(r"Number of subsets $G \subseteq C$")
    ax2.set_ylim(0, 24.5)
    despine(ax2)
    add_panel_label(ax2, "B", x=-0.10, y=1.01)

    # Combined clean legend at top-right / outside? Let's place compactly inside upper-right or above
    h1_l, l1_l = ax2.get_legend_handles_labels()
    h2_l, l2_l = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1_l + h2_l,
        l1_l + l2_l,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.24),
        ncol=2,
        fontsize=7.3,
    )

    save_figure(fig, "fig_hypergraphs")


def plot_fig_certificates(N: np.ndarray, cert1: Dict, cert2: Dict, aut_c1: Dict) -> None:
    """
    Fig 4 (completely redesigned — zero empty bar charts!):
      A: Exact 2D geometry of the alternative polyhedron Q in the (pi_{A_e}, pi_{A_1})
         plane (with lambda_1 = 10), displaying blocking chambers B_1={c_1,c_2},
         B_2={c_1,c_3}, non-minimal interior {c_1,c_2,c_3}, forbidden no-arbitrage
         region, and extreme points q_1=(0,10), q_2=(10,10).
      B: Full 18-reaction signed profit ledger (phi_j) comparing vertex q_1,
         vertex q_2, interior point q_int=(5,10), and the autarkic gains-from-trade
         certificate for G={c_1} (showing pool-price divergence).
    """
    fig = plt.figure(figsize=(10.6, 4.35))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.38], wspace=0.28, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel A: Exact 2D section of Alternative Polyhedron Q ----
    xmax, ymax = 20.0, 20.0

    # Forbidden half-plane: pi_{A_1} < 10 (violates phi_{bio_1} <= 0)
    ax1.add_patch(
        Polygon([(0, 0), (xmax, 0), (xmax, 10), (0, 10)], closed=True,
                facecolor="#F3F4F6", edgecolor="none", hatch="///", alpha=0.75, zorder=1)
    )
    ax1.text(10.0, 4.8, r"Forbidden: $\varphi_{\mathrm{bio}_1} = 10 - \pi_{A_1} > 0$" + "\n(violates no-arbitrage)",
             ha="center", va="center", fontsize=8.0, color=MMUTED, style="italic")

    # Chamber {c_1, c_3}: pi_{A_e} >= pi_{A_1} >= 10
    ax1.add_patch(
        Polygon([(10, 10), (xmax, 10), (xmax, ymax)], closed=True,
                facecolor=MOCHRE, alpha=0.22, edgecolor="none", zorder=2)
    )
    ax1.text(16.1, 12.1, r"$B(\pi,\lambda) = \{c_1, c_3\}$" + "\n(minimal $B_2$)",
             ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8C6011")

    # Interior chamber {c_1, c_2, c_3}: 0 < pi_{A_e} < pi_{A_1}, pi_{A_1} >= 10
    ax1.add_patch(
        Polygon([(0, 10), (10, 10), (xmax, ymax), (0, ymax)], closed=True,
                facecolor=MPURPLE, alpha=0.14, edgecolor="none", zorder=2)
    )
    ax1.text(8.8, 15.0, r"Interior of $Q$:" + "\n" + r"$B(\pi,\lambda) = \{c_1, c_2, c_3\}$" + "\n(non-minimal)",
             ha="center", va="center", fontsize=7.9, color=MPURPLE, fontweight="bold")

    # Boundaries of Q and chambers
    ax1.plot([0, xmax], [10, 10], color=MINK, lw=1.7, zorder=4)
    ax1.plot([10, xmax], [10, ymax], color=MOCHRE, lw=1.8, linestyle="--", zorder=4)
    # Left face ray pi_{A_e} = 0, pi_{A_1} >= 10: B_1 = {c_1, c_2}
    ax1.plot([0, 0], [10, ymax], color=MRED, lw=3.8, solid_capstyle="butt", zorder=5)
    ax1.annotate(
        r"Face $Q_{B_1}$: $B_1=\{c_1,c_2\}$" + "\n" + r"($\pi_{A_e}=0,\ \pi_{A_1}\geq 10$)",
        xy=(0.15, 17.5), xytext=(2.4, 17.8),
        fontsize=7.8, color=MRED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MRED, lw=1.0),
        zorder=6,
    )

    # Vertices q_1, q_2 and interior sample q_int
    ax1.scatter([0], [10], s=95, color=MRED, edgecolor="white", lw=1.4, zorder=7)
    ax1.scatter([10], [10], s=95, color=MOCHRE, edgecolor="white", lw=1.4, zorder=7)
    ax1.scatter([5], [10], s=60, marker="s", color=MPURPLE, edgecolor="white", lw=1.1, zorder=7)

    ax1.annotate(r"Vertex $q_1=(0,10)$", xy=(0.2, 9.7), xytext=(1.2, 7.6),
                 fontsize=8.0, fontweight="bold", color=MRED,
                 arrowprops=dict(arrowstyle="->", color=MRED, lw=0.95))
    ax1.annotate(r"Vertex $q_2=(10,10)$", xy=(10.0, 9.7), xytext=(11.2, 7.6),
                 fontsize=8.0, fontweight="bold", color="#8C6011",
                 arrowprops=dict(arrowstyle="->", color="#8C6011", lw=0.95))
    ax1.annotate(r"$q_{\mathrm{int}}=(5,10)$", xy=(5.0, 10.35), xytext=(4.6, 12.1),
                 fontsize=7.7, color=MPURPLE, ha="center", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=MPURPLE, lw=0.85))

    ax1.text(14.5, 19.0, r"$\varphi_{c_2}=0$ ($\pi_{A_e}=\pi_{A_1}$)", fontsize=7.5, color="#8C6011", rotation=36, ha="center")
    ax1.set_xlim(-0.8, xmax)
    ax1.set_ylim(0, ymax)
    ax1.set_xlabel(r"Pool cofactor price $\pi_{A_e}$ ($\lambda_1=10,\ \beta_G=0$)")
    ax1.set_ylabel(r"Intracellular cofactor price $\pi_{A_1}$")
    despine(ax1)
    add_panel_label(ax1, "A", x=-0.13, y=1.02)

    # ---- Panel B: Signed profit matrix across ALL 18 reactions & 4 certificates ----
    r_idx = {r: j for j, r in enumerate(REACTIONS)}
    Gamma = np.zeros((len(REACTIONS), 2))
    Gamma[r_idx["bio_1"], 0] = 1.0
    Gamma[r_idx["bio_2"], 1] = 1.0

    # q_int = (pi_{A_e}=5, pi_{A_1}=10, lam_1=10)
    pi_int = np.zeros(len(METABOLITES))
    pi_int[METABOLITES.index("A_e")] = 5.0
    pi_int[METABOLITES.index("A_1")] = 10.0
    phi_int = N.T @ pi_int + Gamma @ np.array([10.0, 0.0])

    # Autarky trade certificate for G={c_1}: map to the 18 community reactions
    # (for e_G, d_G, d_D, d_A show the species-2 block where DHA is priced at 10)
    phi_aut = aut_c1["trade_certificate"]["phi_aut"]
    aut_map = {
        "e_G": "e_G2", "d_G": "d_G2", "d_D": "d_D2", "d_A": "d_A2",
        "t_1G": "t_1G", "r_1": "r_1", "t_1D": "t_1D", "bio_1": "bio_1",
        "t_2D": "t_2D", "r_2": "r_2", "r_3": "r_3", "bio_2": "bio_2",
        "c_1": "c_1", "c_2": "c_2", "c_3": "c_3", "c_4": "c_4", "c_5": "c_5", "c_6": "c_6",
    }

    # Select key informative subset of reactions (all 18 grouped cleanly, or all 18 rows!)
    # All 18 rows is crisp and complete! Order: Pool/Niche (4), Native (8), Candidates (6)
    row_order = [
        "e_G", "d_G", "d_D", "d_A",
        "t_1G", "r_1", "t_1D", "bio_1",
        "t_2D", "r_2", "r_3", "bio_2",
        "c_1", "c_2", "c_3", "c_4", "c_5", "c_6",
    ]
    row_labels = [
        r"$e_G$", r"$d_G$", r"$d_D$", r"$d_A$",
        r"$t_{1G}$", r"$r_1$", r"$t_{1D}$", r"$\mathrm{bio}_1$",
        r"$t_{2D}$", r"$r_2$", r"$r_3$", r"$\mathrm{bio}_2$",
        r"$c_1$", r"$c_2$", r"$c_3$", r"$c_4$", r"$c_5$", r"$c_6$",
    ]
    col_labels = [
        r"$q_1$" + "\n" + r"($B_1$)",
        r"$q_2$" + "\n" + r"($B_2$)",
        r"$q_{\mathrm{int}}$" + "\n(non-min)",
        r"$q^{\mathrm{aut}}$" + "\n" + r"(trade $\{c_1\}$)",
    ]

    mat = np.zeros((len(row_order), 4))
    for i, rxn in enumerate(row_order):
        mat[i, 0] = cert1["phi_all"][rxn]
        mat[i, 1] = cert2["phi_all"][rxn]
        mat[i, 2] = float(phi_int[r_idx[rxn]])
        mat[i, 3] = float(phi_aut[aut_map[rxn]])

    # Custom diverging colormap: blue for <=0 (no-arbitrage slack), white at 0, red for >0 (profitable)
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "noarb", [MBLUE, "#D7E6F3", "#FFFFFF", "#F8D7D5", MRED]
    )
    im = ax2.imshow(mat, cmap=cmap, vmin=-10.0, vmax=10.0, aspect="auto")

    # Group separator lines: after d_A (3.5), after bio_2 (11.5)
    ax2.axhline(3.5, color=MINK, lw=1.1)
    ax2.axhline(11.5, color=MINK, lw=1.4)
    ax2.axvline(2.5, color=MINK, lw=1.1, linestyle="--")

    # Annotate every cell with clean values
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if abs(val) < 1e-6:
                txt, col, fw = "0", "#9CA3AF", "normal"
            elif val > 0:
                txt, col, fw = f"+{val:.0f}", "white" if val >= 7 else MINK, "bold"
            else:
                txt, col, fw = f"{val:.0f}", "white" if val <= -7 else MINK, "bold"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col, fontweight=fw)

    # Side group brackets / labels on the right
    ax2.text(3.72, 1.5, "Niche &\nsinks", fontsize=7.4, color=MMUTED, va="center", ha="left", rotation=0)
    ax2.text(3.72, 7.5, "Native\nreactions\n" + r"($\varphi_j\leq 0$)", fontsize=7.4, color=MBLUE, va="center", ha="left")
    ax2.text(3.72, 14.5, "Candidates\n" + r"($\varphi_c>0$" + "\n= blocking)", fontsize=7.4, color=MRED, va="center", ha="left", fontweight="bold")

    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(col_labels, fontsize=7.9)
    ax2.set_yticks(np.arange(len(row_order)))
    ax2.set_yticklabels(row_labels, fontsize=7.6)
    ax2.set_xlim(-0.5, 3.5)
    ax2.tick_params(length=0)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.22, shrink=0.72)
    cbar.set_label(r"Reaction profit $\varphi_j(\pi,\lambda)$", fontsize=8.2)
    cbar.set_ticks([-10, -5, 0, 5, 10])
    add_panel_label(ax2, "B", x=-0.16, y=1.02)

    save_figure(fig, "fig_certificates")


def plot_fig_strategic(N: np.ndarray) -> None:
    """
    Fig 5 (richer, zero titles):
      A: Cooperative feasible regions for ALL THREE key completions ({c_1}, {c_2,c_3}, {c_1,c_6})
         contrasted with their rationed Nash equilibria ((0.25,1), (0,0), (0.5,0)).
      B (top + bottom synced strip): Yield sweep y of c_6 showing V1*(y), optimistic W(y),
         pessimistic W_min(y), and bottom strip showing DHA secretion range sigma_{1,D}(y).
    """
    fig = plt.figure(figsize=(10.4, 4.3))
    gs = GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[3.2, 1.15], hspace=0.14, wspace=0.28, figure=fig)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax2b = fig.add_subplot(gs[1, 1], sharex=ax2)

    # ---- Panel A: Exact polytopes of all three completions in (bio_1, bio_2) space ----
    b1_c1, b2_c1_lo, b2_c1_hi = cooperative_frontier(N, {"c_1"})
    b1_c23, b2_c23_lo, b2_c23_hi = cooperative_frontier(N, {"c_2", "c_3"})
    b1_c16, b2_c16_lo, b2_c16_hi = cooperative_frontier(N, {"c_1", "c_6"})

    ax1.fill_between(b1_c16, b2_c16_lo, b2_c16_hi, color=MRED, alpha=0.10, label=r"$\mathcal{K}(\{c_1,c_6\})$ (coop.)")
    ax1.plot(b1_c16, b2_c16_hi, color=MRED, linestyle="--", lw=1.6)

    ax1.fill_between(b1_c23, b2_c23_lo, b2_c23_hi, color=MTEAL, alpha=0.18, label=r"$\mathcal{K}(\{c_2,c_3\})$ (mutualistic)")
    ax1.plot(b1_c23, b2_c23_hi, color=MTEAL, linestyle="-.", lw=1.8)
    ax1.plot([0.5, 0.5], [0.0, 0.5], color=MTEAL, linestyle="-.", lw=1.4)

    ax1.fill_between(b1_c1, b2_c1_lo, b2_c1_hi, color=MBLUE, alpha=0.22, label=r"$\mathcal{K}(\{c_1\})$ (commensal)")
    ax1.plot(b1_c1, b2_c1_hi, color=MBLUE, lw=1.9)
    ax1.plot([0.25, 0.25], [0.0, 1.0], color=MBLUE, lw=1.2, alpha=0.75)

    # Viability box [0.1, inf) x [0.1, inf)
    ax1.axvline(EPS[0], color=MMUTED, linestyle=":", lw=1.0)
    ax1.axhline(EPS[1], color=MMUTED, linestyle=":", lw=1.0)
    ax1.text(0.108, 1.07, r"$\varepsilon_1=0.1$", fontsize=7.8, color=MMUTED)
    ax1.text(0.015, 0.125, r"$\varepsilon_2=0.1$", fontsize=7.8, color=MMUTED)

    # Nash equilibria of all three completions
    ax1.scatter([0.25], [1.0], s=85, color=MBLUE, edgecolor="white", lw=1.3, zorder=7, label=r"NE $\{c_1\}$: coexistence")
    ax1.scatter([0.50], [0.0], s=85, marker="D", color=MRED, edgecolor="white", lw=1.3, zorder=7, label=r"NE $\{c_1,c_6\}$: Braess collapse")
    ax1.scatter([0.0], [0.0], s=85, marker="X", color=MTEAL, edgecolor="white", lw=1.2, zorder=7, label=r"NE $\{c_2,c_3\}$: no-export collapse")

    # Cooperative optimum of {c_2, c_3} vs its NE at (0,0)
    ax1.scatter([0.50], [0.50], s=52, facecolor="white", edgecolor=MTEAL, lw=1.7, zorder=6)
    ax1.annotate(
        r"refereed opt. $\{c_2,c_3\}$",
        xy=(0.495, 0.505), xytext=(0.315, 0.62),
        fontsize=7.4, color=MTEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MTEAL, lw=0.85),
    )

    # Braess jump arrow
    arr = FancyArrowPatch(
        (0.265, 0.96), (0.492, 0.055),
        connectionstyle="arc3,rad=-0.28",
        arrowstyle="-|>,head_length=5,head_width=3",
        color=MRED, lw=1.25, zorder=6,
    )
    ax1.add_patch(arr)
    ax1.text(0.455, 0.80, "open $c_6$\n(Braess jump)", fontsize=7.9, color=MRED, ha="center", fontweight="bold")

    ax1.set_xlim(-0.025, 0.56)
    ax1.set_ylim(-0.07, 1.15)
    ax1.set_xlabel(r"Producer growth $v_{\mathrm{bio}_1}$")
    ax1.set_ylabel(r"Consumer growth $v_{\mathrm{bio}_2}$")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.98), fontsize=6.9)
    despine(ax1)
    add_panel_label(ax1, "A", x=-0.12, y=1.02)

    # ---- Panel B (top): Yield sweep y -> V1*, W, W_min ----
    y_vals = np.concatenate([np.linspace(0.0, 0.498, 80), [0.5], np.linspace(0.502, 1.0, 80)])
    v1_arr = np.zeros_like(y_vals)
    w_opt_arr = np.zeros_like(y_vals)
    w_pes_arr = np.zeros_like(y_vals)
    for i, yv in enumerate(y_vals):
        r = commensal_analysis(float(yv))
        v1_arr[i] = r["V1_star"]
        w_opt_arr[i] = r["W_optimistic"]
        w_pes_arr[i] = r["W_pessimistic"]

    ax2.axvspan(0.0, 0.5, color=MBLUE, alpha=0.07)
    ax2.axvspan(0.5, 1.0, color=MRED, alpha=0.06)
    ax2.axvline(0.5, color=MINK, linestyle=":", lw=1.1)

    ax2.plot(y_vals, v1_arr, color=MOCHRE, lw=2.0, label=r"Producer $V_1^\ast(y)$")
    ax2.plot(y_vals, w_opt_arr, color=MBLUE, lw=2.2, label=r"Optimistic $W(y)$")
    ax2.plot(y_vals, w_pes_arr, color=MRED, lw=1.8, linestyle="--", label=r"Pessimistic $W_{\min}(y)$")

    ax2.scatter([0.5], [1.0], s=55, facecolor=MBLUE, edgecolor="white", lw=1.1, zorder=7)
    ax2.scatter([0.5], [0.0], s=55, facecolor="white", edgecolor=MRED, lw=1.6, zorder=7)
    ax2.annotate(
        r"$y=\frac{1}{2}$: $W=1$, $W_{\min}=0$" + "\n(Thm. 6.6(d)–(e))",
        xy=(0.506, 0.04), xytext=(0.56, 0.66),
        fontsize=7.7, color=MRED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MRED, lw=0.95, connectionstyle="arc3,rad=0.14"),
    )
    ax2.text(0.25, 1.06, "unique coexistence", fontsize=7.6, color=MBLUE, ha="center", fontweight="bold")
    ax2.text(0.75, 1.06, "consumer extinction", fontsize=7.6, color=MRED, ha="center", fontweight="bold")
    ax2.axhline(EPS[1], color=MMUTED, linestyle=":", lw=0.9)
    ax2.text(0.03, 0.13, r"$\varepsilon_2=0.1$", fontsize=7.5, color=MMUTED)

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.07, 1.16)
    ax2.set_ylabel("Equilibrium growth")
    ax2.legend(loc="center left", bbox_to_anchor=(0.015, 0.63), fontsize=7.4)
    plt.setp(ax2.get_xticklabels(), visible=False)
    despine(ax2)
    add_panel_label(ax2, "B", x=-0.12, y=1.03)

    # ---- Panel B (bottom strip): Producer DHA secretion sigma_{1,D}(y) ----
    ax2b.axvspan(0.0, 0.5, color=MBLUE, alpha=0.07)
    ax2b.axvspan(0.5, 1.0, color=MRED, alpha=0.06)
    ax2b.axvline(0.5, color=MINK, linestyle=":", lw=1.1)
    ax2b.fill_between(y_vals, w_pes_arr, w_opt_arr, color=MRED, alpha=0.28)
    ax2b.plot(y_vals, w_opt_arr, color=MTEAL, lw=2.0, label=r"$\sigma_{1,D}$ on $\operatorname{Opt}_1$")
    ax2b.plot([0.5, 0.5], [0.0, 1.0], color=MRED, lw=2.6, zorder=5)
    ax2b.text(0.25, 0.50, r"$\sigma_{1,D}=1$ (coupled)", fontsize=7.4, color=MTEAL, ha="center", va="center", fontweight="bold")
    ax2b.text(0.75, 0.50, r"$\sigma_{1,D}=0$ (bypassed)", fontsize=7.4, color=MRED, ha="center", va="center", fontweight="bold")
    ax2b.set_ylim(-0.12, 1.18)
    ax2b.set_yticks([0.0, 1.0])
    ax2b.set_ylabel(r"DHA $\sigma_{1,D}$")
    ax2b.set_xlabel(r"Yield $y$ of producer candidate $c_6: G_1 \to y Y_1$")
    despine(ax2b)

    save_figure(fig, "fig_strategic")


def plot_fig_thermo(syn: Dict, rob: Dict) -> None:
    """
    Fig 6 (richer, zero titles):
      A: Syntrophic DHA window with sensitivity envelope under salt-in activity shift (+/- 1.5 kJ/mol).
      B (top + synced bottom strip): Static vs. adaptive robust MDF curves (Thm. 7.4)
         paired with the exact dual bottleneck weights alpha*(s) showing the jump
         from (0, 1/2, 1/2) to (1/3, 1/3, 1/3) at s ~ 0.215.
    """
    fig = plt.figure(figsize=(10.5, 4.4))
    gs = GridSpec(2, 2, width_ratios=[1.02, 1.18], height_ratios=[3.1, 1.15], hspace=0.14, wspace=0.28, figure=fig)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax2b = fig.add_subplot(gs[1, 1], sharex=ax2)

    # ---- Panel A: Syntrophic DHA window + activity-uncertainty shrinkage ----
    dha_mM = np.logspace(0, 2.7, 350)
    xi_m = np.log(dha_mM * 1e-3)
    df_p = -(syn["dGo_p"] + RT * (xi_m + syn["rho_p"]))
    df_q = -(syn["dGo_q"] + RT * (-xi_m + syn["rho_q"]))
    df_min = np.minimum(df_p, df_q)

    # Illustrative salt-in worst-case shift of 1.5 kJ/mol on each side
    shift_salt = 1.5
    df_min_robust = np.minimum(df_p - shift_salt, df_q - shift_salt)

    mask_niche = (dha_mM >= syn["L_mM"]) & (dha_mM <= syn["niche_max_mM"])
    ax1.fill_between(dha_mM[mask_niche], 0.0, df_min[mask_niche], color=MTEAL, alpha=0.17, label="Nominal niche window")
    mask_rob = (df_min_robust >= 0.0) & (dha_mM <= syn["niche_max_mM"])
    ax1.fill_between(dha_mM[mask_rob], 0.0, df_min_robust[mask_rob], color=MTEAL, alpha=0.34, label=r"Robust core ($\delta=1.5$ kJ/mol)")

    mask_over = (dha_mM >= syn["niche_max_mM"]) & (dha_mM <= syn["U_mM"])
    ax1.fill_between(dha_mM[mask_over], 0.0, df_min[mask_over], color=MMUTED, alpha=0.14, label="Exceeds niche cap")

    ax1.plot(dha_mM, df_p, color=MBLUE, lw=2.0, label=r"Producer $-\Delta G'_p$")
    ax1.plot(dha_mM, df_q, color=MOCHRE, lw=2.0, label=r"Consumer $-\Delta G'_q$")
    ax1.plot(dha_mM, df_min_robust, color=MTEAL, lw=1.3, linestyle="--")

    ax1.axhline(0.0, color=MINK, lw=0.85)
    ax1.axvline(syn["niche_max_mM"], color=MRED, linestyle="--", lw=1.2)
    ax1.text(114, 3.6, "niche cap\n100 mM", fontsize=7.6, color=MRED, ha="left")
    ax1.text(syn["L_mM"] * 0.72, 0.55, f"$L={syn['L_mM']:.1f}$", fontsize=7.3, color="#8C6011", ha="right")
    ax1.text(syn["U_mM"] * 1.15, 0.55, f"$U={syn['U_mM']:.0f}$", fontsize=7.3, color=MBLUE, ha="left")

    ax1.scatter([syn["opt_DHA_mM"]], [syn["opt_margin_kJ_mol"]], s=68, color=MTEAL, edgecolor="white", lw=1.2, zorder=7)
    ax1.annotate(
        f"opt. margin\n{syn['opt_margin_kJ_mol']:.2f} kJ/mol\n@ {syn['opt_DHA_mM']:.0f} mM",
        xy=(syn["opt_DHA_mM"], syn["opt_margin_kJ_mol"] + 0.15),
        xytext=(34.0, 7.6),
        ha="center",
        fontsize=7.6, color=MTEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MTEAL, lw=0.95),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(1.0, 500.0)
    ax1.set_ylim(-5.2, 10.6)
    ax1.set_xlabel(r"Extracellular $[\mathrm{DHA}]$ (mM)")
    ax1.set_ylabel("Driving force (kJ/mol)")
    ax1.legend(loc="lower center", fontsize=7.1, ncol=2)
    despine(ax1)
    add_panel_label(ax1, "A", x=-0.12, y=1.02)

    # ---- Panel B (top): Static vs. adaptive robust MDF ----
    s = rob["s_grid"]
    ax2.fill_between(s, rob["mdf_box_static"], rob["mdf_box_adapt"], color=MTEAL, alpha=0.13, label="Adaptive homeostasis gain")
    ax2.plot(s, rob["mdf_str_adapt"], color=MBLUE, lw=2.0, linestyle=":", label="Structured (adaptive, 2 LPs)")
    ax2.plot(s, rob["mdf_str_static"], color=MBLUE, lw=1.9, label="Structured (static, 1 LP)")
    ax2.plot(s, rob["mdf_box_adapt"], color=MTEAL, lw=2.1, linestyle="--", label="Box (adaptive, exact)")
    ax2.plot(s, rob["mdf_box_static"], color=MRED, lw=2.2, label="Box (static, Thm. 7.4(a))")
    ax2.axhline(0.0, color=MINK, lw=0.85)

    sk = rob["s_kink_static_box"]
    yk = float(np.interp(sk, s, rob["mdf_box_static"]))
    ax2.axvline(sk, color=MRED, linestyle=":", lw=1.0, alpha=0.75)
    ax2.scatter([sk], [yk], s=54, color=MRED, edgecolor="white", lw=1.1, zorder=7)
    ax2.annotate(
        f"kink ($s\\approx{sk:.2f}$)",
        xy=(sk, yk), xytext=(0.095, 2.3),
        fontsize=7.8, color=MRED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MRED, lw=0.95),
    )

    sz = rob["s_zero_static_box"]
    sza = rob["s_zero_adapt_box"]
    ax2.scatter([sz, sza], [0.0, 0.0], s=44, marker="x", color=[MRED, MTEAL], linewidths=1.6, zorder=7)
    ax2.text(sz - 0.008, -1.55, f"$s\\approx{sz:.2f}$", fontsize=7.4, color=MRED, ha="right")
    ax2.text(sza - 0.005, 0.75, f"$s\\approx{sza:.2f}$", fontsize=7.4, color=MTEAL, ha="right")

    ax2.set_xlim(0.0, 0.35)
    ax2.set_ylim(-5.5, 14.2)
    ax2.set_ylabel(r"Robust MDF $\mu^\ast$ (kJ/mol)")
    ax2.legend(loc="lower left", fontsize=7.0)
    plt.setp(ax2.get_xticklabels(), visible=False)
    despine(ax2)
    add_panel_label(ax2, "B", x=-0.12, y=1.03)

    # ---- Panel B (bottom strip): Dual bottleneck weights alpha*(s) ----
    al = rob["alphas_box_static"]
    ax2b.stackplot(
        s,
        al[:, 0], al[:, 1], al[:, 2],
        colors=[MRED, MOCHRE, MBLUE],
        alpha=0.82,
        labels=["kinase (29)", "isomerase (8)", "lower step (30)"],
    )
    ax2b.axvline(sk, color="white", linestyle="--", lw=1.2)
    ax2b.text(0.105, 0.25, r"$\alpha_{\mathrm{iso}}=\frac{1}{2}$", fontsize=7.3, color="white", fontweight="bold", ha="center")
    ax2b.text(0.105, 0.75, r"$\alpha_{\mathrm{low}}=\frac{1}{2}$", fontsize=7.3, color="white", fontweight="bold", ha="center")
    ax2b.text(0.285, 0.16, r"$\frac{1}{3}$ kin", fontsize=7.1, color="white", fontweight="bold", ha="center")
    ax2b.text(0.285, 0.50, r"$\frac{1}{3}$ iso", fontsize=7.1, color="white", fontweight="bold", ha="center")
    ax2b.text(0.285, 0.83, r"$\frac{1}{3}$ low", fontsize=7.1, color="white", fontweight="bold", ha="center")
    ax2b.set_ylim(0.0, 1.0)
    ax2b.set_yticks([0.0, 0.5, 1.0])
    ax2b.set_ylabel(r"Weights $\alpha^\ast$")
    ax2b.set_xlabel(r"Activity uncertainty scale $s = (\kappa_+-\kappa_-)/2$")
    despine(ax2b, grid=False)

    save_figure(fig, "fig_thermo")


def plot_fig_toy() -> None:
    """
    Fig 7 (richer, zero titles):
      A: Species 1 conversion polytope per unit G_e with iso-fitness contours,
         critical flat face at y = 1/2 (c_6'), and Braess jump from e_1 to e_2.
      B: Species 2 conversion polytope per unit D_e contrasting selfish growth
         iso-lines (horizontal -> zero export) with cooperative community-value
         iso-lines (sloped -> interior/export regime).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fig.subplots_adjust(wspace=0.28)

    # ---- Panel A: Species 1 conversions per unit G_e ----
    # Iso-fitness contours (v_{bio_1} = const)
    for lvl in [0.125, 0.25, 0.375, 0.50]:
        ax1.axhline(lvl, color="#CBD5E1", lw=0.8, linestyle=":", zorder=1)
    ax1.text(1.12, 0.382, r"iso-$v_{\mathrm{bio}_1}$", fontsize=7.3, color=MMUTED, ha="right")

    # Full polytope with c_6 (y=1)
    ax1.fill([0.0, 1.0, 0.0], [0.0, 0.25, 0.50], color=MBLUE, alpha=0.14, zorder=2)
    ax1.plot([1.0, 0.0], [0.25, 0.50], color=MBLUE, lw=2.2, zorder=4)

    # Critical flat optimal face at y = 0.5 (c_6': 2G -> Y => e_2' = (0, 0.25))
    ax1.plot([0.0, 1.0], [0.25, 0.25], color=MOCHRE, lw=2.4, linestyle="--", zorder=4, label=r"Critical face at $y=\frac{1}{2}$ ($\operatorname{Opt}_1$ flat)")
    ax1.scatter([0.0], [0.25], s=62, facecolor="white", edgecolor=MOCHRE, lw=1.7, zorder=6)
    ax1.text(0.03, 0.272, r"$\mathbf{e}_2'$ ($y=\frac{1}{2}$)", fontsize=7.7, color="#8C6011", fontweight="bold")

    # ECMs e_1 and e_2
    ax1.scatter([1.0], [0.25], s=85, color=MBLUE, edgecolor="white", lw=1.3, zorder=7)
    ax1.scatter([0.0], [0.50], s=88, marker="D", color=MRED, edgecolor="white", lw=1.3, zorder=7)

    # Jump arrow
    arr = FancyArrowPatch(
        (0.96, 0.275), (0.055, 0.492),
        connectionstyle="arc3,rad=0.18",
        arrowstyle="-|>,head_length=5,head_width=3",
        color=MRED, lw=1.35, zorder=5,
    )
    ax1.add_patch(arr)
    ax1.text(0.68, 0.45, "best-response jump\nwhen $c_6$ ($y=1$) opens", fontsize=7.8, color=MRED, ha="center", fontweight="bold")
    ax1.text(0.99, 0.18, r"$\mathbf{e}_1: G_e \to D_e + \frac{1}{4}\mathrm{bio}_1$", fontsize=8.0, color=MBLUE, ha="right", fontweight="bold")
    ax1.text(0.03, 0.545, r"$\mathbf{e}_2: G_e \to \frac{1}{2}\mathrm{bio}_1$ (no DHA)", fontsize=8.0, color=MRED, ha="left", fontweight="bold")

    ax1.set_xlim(-0.08, 1.15)
    ax1.set_ylim(-0.03, 0.63)
    ax1.set_xlabel(r"DHA secreted per unit $G_e$")
    ax1.set_ylabel(r"Biomass $v_{\mathrm{bio}_1}$ per unit $G_e$")
    ax1.legend(loc="lower left", fontsize=7.4)
    despine(ax1, grid=False)
    add_panel_label(ax1, "A", x=-0.13, y=1.02)

    # ---- Panel B: Species 2 conversions per unit D_e (c_3 open) ----
    # Selfish objective iso-lines: v_{bio_2} = const (horizontal)
    for lvl in [0.25, 0.50, 0.75, 1.0]:
        ax2.axhline(lvl, color="#CBD5E1", lw=0.8, linestyle=":", zorder=1)
    # Cooperative objective iso-lines (with species 1 biomass unlocked by A_e):
    # Each exported A_e unlocks 1 unit of bio_1 (up to Y_1 cap = 0.5/unit DHA): slope -1 vs -1.5
    xx = np.linspace(0, 1.05, 50)
    for c_val in [0.6, 1.0, 1.35]:
        ax2.plot(xx, c_val - 1.35 * xx, color=MBLUE, alpha=0.28, lw=1.0, linestyle="-.", zorder=1)

    ax2.fill([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], color=MOCHRE, alpha=0.16, zorder=2)
    ax2.plot([0.0, 1.0], [1.0, 0.0], color=MOCHRE, lw=2.3, zorder=4)

    # Key points: selfish optimum (0, 1), cooperative mutualistic point (0.5, 0.5), pure export (1, 0)
    ax2.scatter([0.0], [1.0], s=88, color=MTEAL, edgecolor="white", lw=1.3, zorder=7)
    ax2.scatter([0.5], [0.5], s=70, facecolor="white", edgecolor=MBLUE, lw=1.8, zorder=7)
    ax2.scatter([1.0], [0.0], s=82, color=MOCHRE, edgecolor="white", lw=1.3, zorder=7)

    ax2.annotate(
        "selfish best response\n(zero cofactor export)",
        xy=(0.025, 0.985), xytext=(0.28, 0.90),
        fontsize=7.9, color=MTEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MTEAL, lw=1.0),
    )
    ax2.annotate(
        "refereed cooperative\nmutualism (0.5, 0.5)",
        xy=(0.515, 0.515), xytext=(0.60, 0.66),
        fontsize=7.7, color=MBLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MBLUE, lw=0.95),
    )
    ax2.text(0.03, 1.045, r"$D_e \to \mathrm{bio}_2$", fontsize=8.0, color=MTEAL, fontweight="bold")
    ax2.text(0.99, 0.065, r"$D_e \to A_e$ (export)", fontsize=8.0, color="#8C6011", ha="right", fontweight="bold")
    ax2.text(0.32, 0.24, "strict 1:1 trade-off:\nexporting $A_e$ sacrifices\nown growth $v_{\\mathrm{bio}_2}$",
             fontsize=7.6, color=MMUTED, ha="center", style="italic")

    ax2.set_xlim(-0.08, 1.15)
    ax2.set_ylim(-0.06, 1.16)
    ax2.set_xlabel(r"Cofactor $A_e$ exported per unit $D_e$")
    ax2.set_ylabel(r"Biomass $v_{\mathrm{bio}_2}$ per unit $D_e$")
    despine(ax2, grid=False)
    add_panel_label(ax2, "B", x=-0.13, y=1.02)

    save_figure(fig, "fig_toy")


# ---------------------------------------------------------------------------
# 8. Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    configure_matplotlib()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    N = build_stoichiometry(y_c6=1.0)

    sec3 = verify_section_3(N)
    cert1 = solve_certificate_vertex(N, {"c_1", "c_2"})
    cert2 = solve_certificate_vertex(N, {"c_1", "c_3"})
    aut_c1 = test_autarky_and_trade({"c_1"})
    aut_c23 = test_autarky_and_trade({"c_2", "c_3"})
    aut_ind = test_autarky_and_trade({"c_1", "c_4", "c_5"})
    census = compute_subset_census(N, theta_G=(0.5, 0.5))

    strat_c1 = commensal_analysis(y_c6=0.0)
    strat_tie = commensal_analysis(y_c6=0.5)
    strat_c6 = commensal_analysis(y_c6=1.0)
    syn = syntrophic_window_data()
    rob = dha_pathway_robustness()

    plot_fig_hypergraphs(census)
    plot_fig_certificates(N, cert1, cert2, aut_c1)
    plot_fig_strategic(N)
    plot_fig_thermo(syn, rob)
    plot_fig_toy()

    rob_json = {k: v for k, v in rob.items() if not isinstance(v, np.ndarray)}
    summary = {
        "section_3_combinatorial": sec3,
        "section_3_64_subset_census": census,
        "section_4_certificates": {"B1": cert1, "B2": cert2},
        "section_5_autarky": {"c1": aut_c1, "c2_c3": aut_c23, "individual_c1_c4_c5": aut_ind},
        "section_6_strategic": {"G_c1": strat_c1, "G_c1_c6prime_y05": strat_tie, "G_c1_c6_y10": strat_c6},
        "section_7_syntrophic_window": syn,
        "section_7_robust_mdf": rob_json,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "======================================================================",
        "  NICHE-AWARE COMMUNITY GAP-FILLING — NUMERICAL VERIFICATION REPORT",
        "======================================================================",
        f"[Sec 2] Stoichiometric matrix N: shape={N.shape}, rank(N)={sec3['rank_N']}",
        f"[Sec 3] Minimal blocking sets B = {sec3['B']}",
        f"[Sec 3] Minimal gap-fills     G = {sec3['G']}",
        f"[Sec 3] Duality G=Tr(B): {sec3['duality_G_eq_TrB']}, B=Tr(G): {sec3['duality_B_eq_TrG']}",
        f"[Sec 3] 64-subset census (totals): "
        + ", ".join(f"{k}={sum(v)}" for k, v in census.items()),
        "----------------------------------------------------------------------",
        f"[Sec 4] Vertex q1 for B1={cert1['B']}: lam={cert1['lambda']}, pi_A1={cert1['pi']['A_1']}, w==phi+: {cert1['w_equals_phi_pos']}",
        f"[Sec 4] Vertex q2 for B2={cert2['B']}: lam={cert2['lambda']}, pi_A1={cert2['pi']['A_1']}, pi_Ae={cert2['pi']['A_e']}, w==phi+: {cert2['w_equals_phi_pos']}",
        "----------------------------------------------------------------------",
        f"[Sec 5] Autarky {{c_1}}: autarkic={aut_c1['autarkic']}, pool sp1={aut_c1['trade_certificate']['pool_prices_sp1']}, sp2={aut_c1['trade_certificate']['pool_prices_sp2']}",
        f"[Sec 5] Autarky {{c_2,c_3}}: autarkic={aut_c23['autarkic']}, pool sp1={aut_c23['trade_certificate']['pool_prices_sp1']}, sp2={aut_c23['trade_certificate']['pool_prices_sp2']}",
        f"[Sec 5] Autarky individual {{c_1,c_4,c_5}}: autarkic={aut_ind['autarkic']}",
        "----------------------------------------------------------------------",
        f"[Sec 6] Commensal G={{c_1}} (y=0):     V1*={strat_c1['V1_star']:.3f}, W={strat_c1['W_optimistic']:.3f}, W_min={strat_c1['W_pessimistic']:.3f}",
        f"[Sec 6] Commensal G={{c_1,c_6'}} (y=.5): V1*={strat_tie['V1_star']:.3f}, W={strat_tie['W_optimistic']:.3f}, W_min={strat_tie['W_pessimistic']:.3f}",
        f"[Sec 6] Commensal G={{c_1,c_6}}  (y=1): V1*={strat_c6['V1_star']:.3f}, W={strat_c6['W_optimistic']:.3f}, W_min={strat_c6['W_pessimistic']:.3f}",
        "----------------------------------------------------------------------",
        f"[Sec 7] Syntrophic DHA window: ({syn['L_mM']}, {syn['U_mM']}) mM; niche cap={syn['niche_max_mM']} mM; opt={syn['opt_margin_kJ_mol']} kJ/mol @ {syn['opt_DHA_mM']} mM",
        f"[Sec 7] Nominal MDF={rob_json['nominal_MDF_kJ_mol']} kJ/mol, weights={rob_json['nominal_bottleneck_weights']}",
        f"[Sec 7] Static box kink at s={rob_json['s_kink_static_box']} (post-kink={rob_json['post_kink_weights']}), zero at s={rob_json['s_zero_static_box']} (adapt zero at s={rob_json['s_zero_adapt_box']})",
        "======================================================================",
        "ALL THEOREMS VERIFIED AND ALL 5 HIGH-INFORMATION FIGURES SAVED.",
    ]
    report = "\n".join(lines)
    (RES_DIR / "verification_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
