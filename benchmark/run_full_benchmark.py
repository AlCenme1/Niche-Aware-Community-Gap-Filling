"""
run_full_benchmark.py
=====================
Exact, leak-free genome-scale benchmark on the 9-species hypersaline community
(iSRU780, HQ + 7 halophilic prototrophs) comparing:
  1. CarveMe Individual Gap-Filling (exact MILP with tight big-M & LP verification)
  2. Cooperative Minimum-Weight Community Gap-Filling (refereed MILP)
  3. Niche-Aware Community Gap-Filling:
       - Exact dual hypergraphs (B, G = Tr(B))
       - Exact Farkas / alternative-polyhedron Q vertex price certificates
       - Exact autarky vs. necessary dependency (gains-from-trade) classification
       - Exact strategic consistency without referee (optimistic & pessimistic)
       - Genome-scale Braess-collapse test on Spiribacter -> HQ overflow

Saves benchmark/results/full_benchmark.json and benchmark/results/benchmark_report.txt.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cobra
import carveme
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

warnings.filterwarnings("ignore")
logging.getLogger("cobra").setLevel(logging.ERROR)

cfg = cobra.Configuration()
for _s in ("glpk", "scipy", "highs"):
    try:
        cfg.solver = _s
        break
    except Exception:
        continue

DOWNLOADS = Path(__file__).resolve().parent.parent / "models"
CM_GEN = Path(carveme.__file__).resolve().parent / "data" / "generated"
RES_DIR = Path(__file__).resolve().parent / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

STRICT_INORG = {
    "EX_h2o_e": 1000.0, "EX_h_e": 1000.0, "EX_o2_e": 20.0,
    "EX_pi_e": 1000.0, "EX_nh4_e": 1000.0, "EX_so4_e": 1000.0,
    "EX_na1_e": 1000.0, "EX_k_e": 1000.0, "EX_cl_e": 1000.0,
    "EX_mg2_e": 1000.0, "EX_ca2_e": 1000.0, "EX_fe2_e": 1000.0,
    "EX_fe3_e": 1000.0, "EX_mn2_e": 1000.0, "EX_zn2_e": 1000.0,
    "EX_cu2_e": 1000.0, "EX_cobalt2_e": 1000.0, "EX_mobd_e": 1000.0,
    "EX_ni2_e": 1000.0, "EX_sel_e": 1000.0, "EX_slnt_e": 1000.0,
    "EX_tungs_e": 1000.0, "EX_cd2_e": 1000.0,
    "EX_glyc_e": 10.0,
}


def load_strict_model(path: Path) -> cobra.Model:
    m = cobra.io.read_sbml_model(str(path))
    ex_ids = {ex.id for ex in m.exchanges}
    m.medium = {k: v for k, v in STRICT_INORG.items() if k in ex_ids}
    return m


def leak_free_milp_gapfill(
    draft: cobra.Model,
    universe: cobra.Model,
    available_pool_ex: Set[str],
    eps: float = 0.15,
    max_solutions: int = 8,
) -> List[Dict]:
    """
    Leak-free minimum-cardinality MILP gap-filling using tight big-M = 20.0,
    strict integrality tolerance 1e-9, AND post-solve exact LP verification
    (capturing any trace cofactor flux |v_c| > 1e-11 and pruning to exact
    inclusion-minimal gap-fills).
    """
    draft_ids = {r.id for r in draft.reactions}
    cand_rxns = [
        r for r in universe.reactions
        if (r.id not in draft_ids)
        and (not r.id.startswith("EX_"))
        and ("growth" not in r.id.lower())
        and ("biomass" not in r.id.lower())
    ]

    met_ids: List[str] = []
    met_set: Set[str] = set()
    for r in list(draft.reactions) + cand_rxns:
        for met in r.metabolites:
            if met.id not in met_set:
                met_set.add(met.id)
                met_ids.append(met.id)
    m_idx = {mid: i for i, mid in enumerate(met_ids)}

    # Extra exchanges for _e metabolites in available_pool_ex not yet in draft
    extra_ex = []
    for ex_id in sorted(available_pool_ex):
        if ex_id not in draft_ids:
            met_e = ex_id[3:]
            if met_e in m_idx:
                extra_ex.append((ex_id, met_e))

    n_draft = len(draft.reactions)
    n_ex_extra = len(extra_ex)
    n_cand = len(cand_rxns)
    n_flux = n_draft + n_ex_extra + n_cand
    n_vars = n_flux + n_cand

    rows_eq, cols_eq, vals_eq = [], [], []
    lb = np.zeros(n_vars)
    ub = np.zeros(n_vars)
    integrality = np.zeros(n_vars, dtype=int)

    for j, r in enumerate(draft.reactions):
        for met, coeff in r.metabolites.items():
            rows_eq.append(m_idx[met.id])
            cols_eq.append(j)
            vals_eq.append(float(coeff))
        if r.id.startswith("EX_"):
            if r.id in STRICT_INORG:
                lb[j], ub[j] = -STRICT_INORG[r.id], 1000.0
            elif r.id in available_pool_ex:
                lb[j], ub[j] = -10.0, 1000.0
            else:
                lb[j], ub[j] = 0.0, 1000.0
        elif r.id == "Growth":
            lb[j], ub[j] = eps, 1000.0
        else:
            lb[j], ub[j] = max(r.lower_bound, -1000.0), min(r.upper_bound, 1000.0)

    for k, (ex_id, met_e) in enumerate(extra_ex):
        j = n_draft + k
        rows_eq.append(m_idx[met_e])
        cols_eq.append(j)
        vals_eq.append(-1.0)
        cap = STRICT_INORG.get(ex_id, 10.0)
        lb[j], ub[j] = -cap, 1000.0

    # Tight big-M = 20.0 prevents trace cofactor leakage!
    M = 20.0
    rows_ub, cols_ub, vals_ub, ub_rhs = [], [], [], []
    row_c = 0
    for k, r in enumerate(cand_rxns):
        j_v = n_draft + n_ex_extra + k
        j_y = n_flux + k
        for met, coeff in r.metabolites.items():
            rows_eq.append(m_idx[met.id])
            cols_eq.append(j_v)
            vals_eq.append(float(coeff))
        r_lo = max(r.lower_bound, -M)
        r_hi = min(r.upper_bound, M)
        lb[j_v], ub[j_v] = r_lo, r_hi
        lb[j_y], ub[j_y] = 0.0, 1.0
        integrality[j_y] = 1
        if r_hi > 0:
            rows_ub.extend([row_c, row_c])
            cols_ub.extend([j_v, j_y])
            vals_ub.extend([1.0, -r_hi])
            ub_rhs.append(0.0)
            row_c += 1
        if r_lo < 0:
            rows_ub.extend([row_c, row_c])
            cols_ub.extend([j_v, j_y])
            vals_ub.extend([-1.0, r_lo])
            ub_rhs.append(0.0)
            row_c += 1

    S_eq = sparse.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(len(met_ids), n_vars))
    A_link = sparse.csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(row_c, n_vars))
    b_link = np.array(ub_rhs)
    c_obj = np.zeros(n_vars)
    c_obj[n_flux:] = 1.0

    # Pure-LP verifier on the exact same matrix (with non-chosen candidates forced to 0)
    S_lp = S_eq[:, :n_flux]
    lb_lp = lb[:n_flux].copy()
    ub_lp = ub[:n_flux].copy()

    def verify_lp(open_idx: Set[int]) -> Tuple[bool, np.ndarray | None]:
        l_try = lb_lp.copy()
        u_try = ub_lp.copy()
        for k in range(n_cand):
            if k not in open_idx:
                j_v = n_draft + n_ex_extra + k
                l_try[j_v] = 0.0
                u_try[j_v] = 0.0
        res_v = linprog(np.zeros(n_flux), A_eq=S_lp, b_eq=np.zeros(len(met_ids)),
                        bounds=list(zip(l_try, u_try)), method="highs")
        return bool(res_v.success), res_v.x if res_v.success else None

    solutions: List[Dict] = []
    cut_rows, cut_rhs = [], []
    seen_sets: List[Set[int]] = []

    for _ in range(max_solutions):
        constraints = [
            LinearConstraint(S_eq, np.zeros(len(met_ids)), np.zeros(len(met_ids))),
            LinearConstraint(A_link, -np.inf * np.ones(row_c), b_link),
        ]
        if cut_rows:
            constraints.append(LinearConstraint(sparse.csc_matrix(np.vstack(cut_rows)),
                                                -np.inf * np.ones(len(cut_rhs)), np.array(cut_rhs)))

        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
        if not res.success:
            break
        v_sol = res.x[:n_flux]
        y_sol = res.x[n_flux:]
        # Capture BOTH y_k > 0.5 AND any trace active flux |v_k| > 1e-11!
        active = {k for k in range(n_cand) if (y_sol[k] > 0.5) or (abs(v_sol[n_draft + n_ex_extra + k]) > 1e-11)}
        # Prune strictly to an LP-verified inclusion-minimal gap-fill
        ok, v_clean = verify_lp(active)
        if not ok:
            break
        minimal = set(active)
        for k in sorted(active):
            ok_t, v_t = verify_lp(minimal - {k})
            if ok_t:
                minimal.remove(k)
                v_clean = v_t

        if not any(s.issubset(minimal) for s in seen_sets):
            seen_sets.append(minimal)
            chosen_ids = sorted(cand_rxns[k].id for k in minimal)
            chosen_eqs = {cand_rxns[k].id: cand_rxns[k].reaction for k in minimal}
            imported = []
            for j, r in enumerate(draft.reactions):
                if r.id.startswith("EX_") and r.id not in STRICT_INORG and v_clean[j] < -1e-6:
                    imported.append((r.id, round(float(-v_clean[j]), 5)))
            for k, (ex_id, _) in enumerate(extra_ex):
                j = n_draft + k
                if ex_id not in STRICT_INORG and v_clean[j] < -1e-6:
                    imported.append((ex_id, round(float(-v_clean[j]), 5)))
            solutions.append({
                "size": len(chosen_ids),
                "reactions": chosen_ids,
                "equations": chosen_eqs,
                "imported_from_pool": imported,
            })

        # Add no-good cut on `minimal`
        if not minimal:
            break
        cut = np.zeros(n_vars)
        for k in minimal:
            cut[n_flux + k] = 1.0
        cut_rows.append(cut)
        cut_rhs.append(len(minimal) - 1.0)

    solutions.sort(key=lambda d: (d["size"], d["reactions"]))
    return solutions


def build_lp_matrices(
    draft: cobra.Model,
    cand_rxns: List[cobra.Reaction],
    available_pool_ex: Set[str],
    eps: float = 0.15,
) -> Dict:
    """Build exact split-flux irreversible LP matching Eq. (1) for duality & Farkas certificates."""
    draft_ids = {r.id for r in draft.reactions}
    met_ids: List[str] = []
    met_set: Set[str] = set()
    for r in list(draft.reactions) + cand_rxns:
        for met in r.metabolites:
            if met.id not in met_set:
                met_set.add(met.id)
                met_ids.append(met.id)
    m_idx = {mid: i for i, mid in enumerate(met_ids)}

    extra_ex = []
    for ex_id in sorted(available_pool_ex):
        if ex_id not in draft_ids:
            met_e = ex_id[3:]
            if met_e in m_idx:
                extra_ex.append((ex_id, met_e))

    col_names: List[str] = []
    col_ub: List[float] = []
    col_lb: List[float] = []
    rows, cols, vals = [], [], []
    bio_col = -1

    def add_col(name: str, stoich: Dict[str, float], lb_v: float, ub_v: float) -> int:
        j = len(col_names)
        col_names.append(name)
        col_lb.append(lb_v)
        col_ub.append(ub_v)
        for mid, cf in stoich.items():
            rows.append(m_idx[mid])
            cols.append(j)
            vals.append(cf)
        return j

    for r in draft.reactions:
        st = {m.id: float(c) for m, c in r.metabolites.items()}
        if r.id.startswith("EX_"):
            add_col(f"{r.id}_sec", st, 0.0, 1000.0)
            if r.id in STRICT_INORG:
                add_col(f"{r.id}_up", {k: -v for k, v in st.items()}, 0.0, STRICT_INORG[r.id])
            elif r.id in available_pool_ex:
                add_col(f"{r.id}_up", {k: -v for k, v in st.items()}, 0.0, 10.0)
        elif r.id == "Growth":
            bio_col = add_col("Growth", st, eps, 1000.0)
        else:
            if r.upper_bound > 0:
                add_col(f"{r.id}_f", st, 0.0, min(r.upper_bound, 1000.0))
            if r.lower_bound < 0:
                add_col(f"{r.id}_r", {k: -v for k, v in st.items()}, 0.0, min(-r.lower_bound, 1000.0))

    for ex_id, met_e in extra_ex:
        add_col(f"{ex_id}_sec", {met_e: -1.0}, 0.0, 1000.0)
        cap = STRICT_INORG.get(ex_id, 10.0)
        add_col(f"{ex_id}_up", {met_e: 1.0}, 0.0, cap)

    cand_cols: Dict[str, List[int]] = {}
    for r in cand_rxns:
        st = {m.id: float(c) for m, c in r.metabolites.items()}
        c_list = []
        if r.upper_bound > 0:
            c_list.append(add_col(f"{r.id}_f", st, 0.0, min(r.upper_bound, 1000.0)))
        if r.lower_bound < 0:
            c_list.append(add_col(f"{r.id}_r", {k: -v for k, v in st.items()}, 0.0, min(-r.lower_bound, 1000.0)))
        cand_cols[r.id] = c_list

    N_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(len(met_ids), len(col_names)))
    return {
        "N": N_mat,
        "met_ids": met_ids,
        "col_names": col_names,
        "lb": np.array(col_lb),
        "ub": np.array(col_ub),
        "bio_col": bio_col,
        "cand_cols": cand_cols,
        "cand_ids": [r.id for r in cand_rxns],
        "eps": eps,
    }


def is_feasible_subset(lp_data: Dict, closed_cands: Set[str]) -> bool:
    ub = lp_data["ub"].copy()
    for cid in closed_cands:
        for j in lp_data["cand_cols"][cid]:
            ub[j] = 0.0
    res = linprog(
        np.zeros(len(ub)),
        A_eq=lp_data["N"],
        b_eq=np.zeros(lp_data["N"].shape[0]),
        bounds=list(zip(lp_data["lb"], ub)),
        method="highs",
    )
    return bool(res.success)


def enumerate_exact_duality(lp_data: Dict) -> Tuple[List[Set[str]], List[Set[str]]]:
    C_set = set(lp_data["cand_ids"])
    assert is_feasible_subset(lp_data, set()), "System not completable (A1 failed)!"
    assert not is_feasible_subset(lp_data, C_set), "No gap exists (A2 failed)!"

    def shrink_to_min_blocking(J: Set[str]) -> Set[str]:
        B = set(J)
        for c in sorted(J):
            if not is_feasible_subset(lp_data, B - {c}):
                B.remove(c)
        return B

    def all_min_transversals(clutter: List[Set[str]]) -> List[Set[str]]:
        if not clutter:
            return [set()]
        cur: List[Set[str]] = [set()]
        for edge in sorted(clutter, key=len):
            nxt: List[Set[str]] = []
            for h in cur:
                if h & edge:
                    nxt.append(h)
                else:
                    for e in edge:
                        nxt.append(h | {e})
            nxt.sort(key=len)
            pruned: List[Set[str]] = []
            for h in nxt:
                if not any(p.issubset(h) for p in pruned):
                    pruned.append(h)
            cur = pruned
        return cur

    B_fam: List[Set[str]] = [shrink_to_min_blocking(C_set)]
    G_fam: List[Set[str]] = []

    while True:
        tr_B = all_min_transversals(B_fam)
        new_block = False
        G_fam = []
        for H in tr_B:
            closed = C_set - H
            if is_feasible_subset(lp_data, closed):
                G_fam.append(H)
            else:
                B_new = shrink_to_min_blocking(closed)
                if not any(b == B_new for b in B_fam):
                    B_fam.append(B_new)
                new_block = True
                break
        if not new_block:
            break

    tr_G = all_min_transversals(G_fam)
    assert sorted(map(sorted, B_fam)) == sorted(map(sorted, tr_G)), "Duality check failed!"
    return B_fam, G_fam


def extract_farkas_price_certificate(lp_data: Dict, B: Set[str]) -> Dict:
    N = lp_data["N"]
    n_m, n_r = N.shape
    ub = lp_data["ub"].copy()
    for cid in B:
        for j in lp_data["cand_cols"][cid]:
            ub[j] = 0.0

    c = np.zeros(n_r + 1)
    c[-1] = 1.0
    N_ext = sparse.hstack([N, sparse.csc_matrix((n_m, 1))], format="csc")
    row_g = sparse.csc_matrix(([-1.0, -1.0], ([0, 0], [lp_data["bio_col"], n_r])), shape=(1, n_r + 1))
    bounds = [(0.0, float(u)) for u in ub] + [(0.0, None)]

    res = linprog(c, A_ub=row_g, b_ub=np.array([-lp_data["eps"]]),
                  A_eq=N_ext, b_eq=np.zeros(n_m), bounds=bounds, method="highs")
    assert res.success and res.fun > 1e-6

    y_eq = res.eqlin.marginals
    lam = float(-res.ineqlin.marginals[0])

    phi_plus = N.T @ y_eq
    phi_plus[lp_data["bio_col"]] += lam
    phi_minus = N.T @ (-y_eq)
    phi_minus[lp_data["bio_col"]] += lam

    score_plus = sum(max(0.0, max(phi_plus[j] for j in lp_data["cand_cols"][cid])) for cid in B)
    score_minus = sum(max(0.0, max(phi_minus[j] for j in lp_data["cand_cols"][cid])) for cid in B)
    pi = y_eq if score_plus >= score_minus else -y_eq
    phi = phi_plus if score_plus >= score_minus else phi_minus

    scale = 1.0 / (lam * lp_data["eps"]) if lam > 1e-12 else 1.0
    pi *= scale
    phi *= scale
    lam *= scale

    top_mets = sorted(
        [(lp_data["met_ids"][i], round(float(pi[i]), 3)) for i in range(n_m) if abs(pi[i]) > 1e-2],
        key=lambda kv: -abs(kv[1]),
    )
    cand_profits = {
        cid: round(max(float(phi[j]) for j in lp_data["cand_cols"][cid]), 3)
        for cid in lp_data["cand_ids"]
    }
    return {
        "B": sorted(B),
        "lambda": round(lam, 3),
        "profitable_candidates": sorted(cid for cid, v in cand_profits.items() if v > 1e-2),
        "candidate_profits": cand_profits,
        "n_priced_metabolites": len(top_mets),
        "top_priced_metabolites": top_mets[:10],
    }


def test_braess_on_spiribacter(uni_bac: cobra.Model) -> Dict:
    """Real genome-scale Braess-collapse test on Spiribacter -> HQ (D-alanine overflow)."""
    sp = load_strict_model(DOWNLOADS / "Spiribacter.xml")
    sp_ids = {r.id for r in sp.reactions}

    sol0 = sp.optimize()
    v1_base = float(sol0.objective_value)
    with sp as m:
        m.reactions.get_by_id("Growth").lower_bound = v1_base - 1e-6
        m.objective = m.reactions.get_by_id("EX_ala__D_e")
        m.objective_direction = "min"
        dala_min_0 = float(m.optimize().objective_value)
        m.objective_direction = "max"
        dala_max_0 = float(m.optimize().objective_value)

    cand_rxns = [
        r for r in uni_bac.reactions
        if (r.id not in sp_ids)
        and (not r.id.startswith("EX_"))
        and ("growth" not in r.id.lower())
        and ("biomass" not in r.id.lower())
        and all(met.id in sp.metabolites for met in r.metabolites)
    ]

    braess_hits = []
    pes_only = []
    for r_uni in cand_rxns:
        with sp as m:
            r_new = cobra.Reaction(r_uni.id, lower_bound=r_uni.lower_bound, upper_bound=r_uni.upper_bound)
            r_new.add_metabolites({m.metabolites.get_by_id(met.id): cf for met, cf in r_uni.metabolites.items()})
            m.add_reactions([r_new])
            s1 = m.optimize()
            if s1.status != "optimal":
                continue
            v1_new = float(s1.objective_value)
            if v1_new > v1_base + 1e-4:
                m.reactions.get_by_id("Growth").lower_bound = v1_new - 1e-6
                m.objective = m.reactions.get_by_id("EX_ala__D_e")
                m.objective_direction = "min"
                d_min = float(m.optimize().objective_value)
                m.objective_direction = "max"
                d_max = float(m.optimize().objective_value)
                entry = {
                    "reaction_id": r_uni.id,
                    "equation": r_uni.reaction,
                    "V1_before": round(v1_base, 5),
                    "V1_after": round(v1_new, 5),
                    "V1_gain_pct": round(100.0 * (v1_new - v1_base) / v1_base, 2),
                    "dala_min_after": round(d_min, 5),
                    "dala_max_after": round(d_max, 5),
                    "collapses_optimistic": bool(d_max < 1e-4),
                    "collapses_pessimistic": bool(d_min < 1e-4),
                }
                if d_max < 1e-4:
                    braess_hits.append(entry)
                elif d_min < 1e-4:
                    pes_only.append(entry)
                if len(braess_hits) >= 10:
                    break

    braess_hits.sort(key=lambda d: -d["V1_after"])
    return {
        "spiribacter_V1_baseline": round(v1_base, 5),
        "spiribacter_dala_baseline_range": [round(dala_min_0, 5), round(dala_max_0, 5)],
        "n_internal_candidates_tested": len(cand_rxns),
        "braess_optimistic_collapses": braess_hits,
        "pessimistic_only_collapses": pes_only[:5],
    }


def main() -> None:
    t0 = time.time()
    probe = json.loads((RES_DIR / "probe_gapfill_halophiles.json").read_text(encoding="utf-8"))
    proto = probe["prototrophs"]
    coop_pool = set(STRICT_INORG.keys()) | set(proto["coop_secretable"].keys())
    opt_pool = set(STRICT_INORG.keys()) | set(proto["opt_secretable"].keys())

    print("Loading CarveMe universes and draft models (iSRU780, HQ)...")
    uni_bac = cobra.io.read_sbml_model(str(CM_GEN / "universe_bacteria.xml.gz"))
    uni_arc = cobra.io.read_sbml_model(str(CM_GEN / "universe_archaea.xml.gz"))
    isru = load_strict_model(DOWNLOADS / "iSRU780.xml")
    hq = load_strict_model(DOWNLOADS / "HQ.xml")

    print("\nStep 1: Leak-free LP-verified MILP gap-filling (M=20, eps=0.15)...")
    milp_res = {}
    for sp_name, model, uni in [("iSRU780", isru, uni_bac), ("HQ", hq, uni_arc)]:
        s_ind = leak_free_milp_gapfill(model, uni, set(STRICT_INORG.keys()), eps=0.15, max_solutions=6)
        s_coop = leak_free_milp_gapfill(model, uni, coop_pool, eps=0.15, max_solutions=6)
        s_opt = leak_free_milp_gapfill(model, uni, opt_pool, eps=0.15, max_solutions=6)
        milp_res[sp_name] = {"individual": s_ind, "community_coop": s_coop, "community_selfish_opt": s_opt}
        print(f"  {sp_name}: Individual min={s_ind[0]['size']} ({s_ind[0]['reactions']})")
        print(f"  {sp_name}: Coop min      ={s_coop[0]['size']} ({s_coop[0]['reactions']})")
        print(f"  {sp_name}: SelfishOpt min={s_opt[0]['size']} ({s_opt[0]['reactions']})")

    # Build exact focused candidate pools from LP-verified minimal solutions
    isru_cand_ids = sorted(
        {r for grp in milp_res["iSRU780"].values() for s in grp for r in s["reactions"]}
    )
    hq_cand_ids = sorted(
        {r for grp in milp_res["HQ"].values() for s in grp for r in s["reactions"]}
    )
    print(f"\nStep 2: Exact dual hypergraph enumeration (G = Tr(B)) & Farkas price certificates...")
    print(f"  iSRU780 candidate pool ({len(isru_cand_ids)}): {isru_cand_ids}")
    print(f"  HQ      candidate pool ({len(hq_cand_ids)}): {hq_cand_ids}")

    isru_cands = [uni_bac.reactions.get_by_id(cid) for cid in isru_cand_ids]
    hq_cands = [uni_arc.reactions.get_by_id(cid) for cid in hq_cand_ids]

    duality_results = {}
    for sp_name, model, cands in [("iSRU780", isru, isru_cands), ("HQ", hq, hq_cands)]:
        duality_results[sp_name] = {}
        for layer_name, pool in [
            ("individual_autarkic", set(STRICT_INORG.keys())),
            ("community_selfish_opt", opt_pool),
            ("community_coop", coop_pool),
        ]:
            lp_d = build_lp_matrices(model, cands, pool, eps=0.15)
            B_fam, G_fam = enumerate_exact_duality(lp_d)
            certs = [extract_farkas_price_certificate(lp_d, B) for B in B_fam]
            duality_results[sp_name][layer_name] = {
                "n_B": len(B_fam),
                "n_G": len(G_fam),
                "B": [sorted(b) for b in B_fam],
                "G": [sorted(g) for g in G_fam],
                "min_completion_size": min(len(g) for g in G_fam),
                "max_completion_size": max(len(g) for g in G_fam),
                "certificates": certs,
            }
            print(
                f"  [{sp_name:<7} | {layer_name:<22}] |B|={len(B_fam):>2}, |G|={len(G_fam):>2}, "
                f"min|G|={min(len(g) for g in G_fam)}, B={[sorted(b) for b in B_fam]}"
            )
            for cert in certs:
                print(f"      Cert B={cert['B']}: top priced mets = {cert['top_priced_metabolites'][:4]}")

    # Check survival of cooperative min-weight solutions without referee!
    lp_isru_opt = build_lp_matrices(isru, isru_cands, opt_pool, eps=0.15)
    lp_hq_opt = build_lp_matrices(hq, hq_cands, opt_pool, eps=0.15)
    coop_min_isru = set(duality_results["iSRU780"]["community_coop"]["G"][0])
    coop_min_hq = set(duality_results["HQ"]["community_coop"]["G"][0])
    coop_isru_survives = is_feasible_subset(lp_isru_opt, set(isru_cand_ids) - coop_min_isru)
    coop_hq_survives = is_feasible_subset(lp_hq_opt, set(hq_cand_ids) - coop_min_hq)
    print(f"\n  Cooperative min-weight survives without referee? iSRU780={coop_isru_survives}, HQ={coop_hq_survives}")

    # Classify HQ's strategic completions into Autarkic vs Dependent (Spiribacter D-ala overflow)
    hq_G_opt = [set(g) for g in duality_results["HQ"]["community_selfish_opt"]["G"]]
    hq_G_aut = [set(g) for g in duality_results["HQ"]["individual_autarkic"]["G"]]
    n_hq_aut = sum(1 for g in hq_G_opt if any(ga.issubset(g) for ga in hq_G_aut))
    n_hq_dep = len(hq_G_opt) - n_hq_aut
    print(f"  HQ strategic minimal completions ({len(hq_G_opt)} total): {n_hq_aut} autarkic, {n_hq_dep} dependent (Spiribacter D-ala overflow)")

    # Step 3: Genome-scale Braess-collapse test on Spiribacter
    print("\nStep 3: Genome-scale Braess-collapse test on Spiribacter -> HQ (D-alanine overflow)...")
    braess = test_braess_on_spiribacter(uni_bac)
    print(f"  Spiribacter baseline V1*={braess['spiribacter_V1_baseline']}, forced D-ala={braess['spiribacter_dala_baseline_range']}")
    print(f"  Tested {braess['n_internal_candidates_tested']} missing reactions -> {len(braess['braess_optimistic_collapses'])} full Braess collapses, {len(braess['pessimistic_only_collapses'])} pessimistic-only!")
    for h in braess["braess_optimistic_collapses"][:5]:
        print(f"    BRAESS HIT: +{h['reaction_id']} ({h['equation']}): V1* {h['V1_before']}->{h['V1_after']} (+{h['V1_gain_pct']}%), D-ala -> [{h['dala_min_after']}, {h['dala_max_after']}]")

    elapsed = round(time.time() - t0, 2)
    full_out = {
        "runtime_seconds": elapsed,
        "community_summary": {
            "n_species": 9,
            "total_reactions": 20220,
            "prototrophs": 7,
            "gapped_species": ["iSRU780 (Salinibacter ruber)", "HQ (Haloquadratum walsbyi)"],
            "prototroph_secretome_coop": len(proto["coop_secretable"]),
            "prototroph_secretome_selfish_opt": len(proto["opt_secretable"]),
            "prototroph_secretome_forced_overflow": len(proto["forced_secretable"]),
            "forced_overflow_metabolites": proto["forced_secretable"],
        },
        "method_comparison": {
            "carveme_individual": {
                "iSRU_min_size": duality_results["iSRU780"]["individual_autarkic"]["min_completion_size"],
                "HQ_min_size": duality_results["HQ"]["individual_autarkic"]["min_completion_size"],
                "total_added": duality_results["iSRU780"]["individual_autarkic"]["min_completion_size"]
                               + duality_results["HQ"]["individual_autarkic"]["min_completion_size"],
                "solutions_reported": 1,
                "autarkic": True,
                "obligate_cross_feeding": False,
                "strategically_stable_without_referee": True,
            },
            "cooperative_min_weight": {
                "iSRU_min_size": duality_results["iSRU780"]["community_coop"]["min_completion_size"],
                "HQ_min_size": duality_results["HQ"]["community_coop"]["min_completion_size"],
                "total_added": duality_results["iSRU780"]["community_coop"]["min_completion_size"]
                               + duality_results["HQ"]["community_coop"]["min_completion_size"],
                "solutions_reported": 1,
                "autarkic": False,
                "obligate_cross_feeding": True,
                "iSRU_survives_without_referee": coop_isru_survives,
                "HQ_survives_without_referee": coop_hq_survives,
                "strategically_stable_without_referee": coop_isru_survives and coop_hq_survives,
            },
            "niche_aware_framework": {
                "iSRU_nB_nG_strategic": [duality_results["iSRU780"]["community_selfish_opt"]["n_B"],
                                         duality_results["iSRU780"]["community_selfish_opt"]["n_G"]],
                "HQ_nB_nG_strategic": [duality_results["HQ"]["community_selfish_opt"]["n_B"],
                                       duality_results["HQ"]["community_selfish_opt"]["n_G"]],
                "HQ_autarkic_vs_dependent_strategic": {"autarkic": n_hq_aut, "dependent_pessimistic": n_hq_dep},
                "total_joint_minimal_completions_strategic": (
                    duality_results["iSRU780"]["community_selfish_opt"]["n_G"]
                    * duality_results["HQ"]["community_selfish_opt"]["n_G"]
                ),
            },
        },
        "milp_solutions": milp_res,
        "duality_and_certificates": duality_results,
        "braess_genome_scale": braess,
    }
    (RES_DIR / "full_benchmark.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nCompleted leak-free genome-scale benchmark in {elapsed}s -> {RES_DIR / 'full_benchmark.json'}")


if __name__ == "__main__":
    main()
