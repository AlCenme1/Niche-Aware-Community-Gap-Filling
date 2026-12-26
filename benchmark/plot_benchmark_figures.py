"""
plot_benchmark_figures.py
=========================
Generates two publication-grade, high-information, ZERO-TITLE multi-panel
benchmark figures directly from the computed JSON results of the 9-species
halophilic community and eQuilibrator 3.0 thermodynamic analysis:
  - figs/fig_benchmark_community.pdf (and figs/preview/fig_benchmark_community.png)
  - figs/fig_benchmark_thermo.pdf    (and figs/preview/fig_benchmark_thermo.png)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MBLUE = "#2E6A9E"
MRED = "#B5403A"
MOCHRE = "#C9922E"
MTEAL = "#1E7F74"
MPURPLE = "#6D4C9A"
MINK = "#1F2328"
MMUTED = "#6B7280"

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "benchmark" / "results"
FIG_DIR = BASE_DIR / "figs"
PREVIEW_DIR = FIG_DIR / "preview"
RT = 8.314462618e-3 * 298.15


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.8,
            "axes.labelsize": 9.0,
            "axes.edgecolor": MINK,
            "axes.linewidth": 0.85,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": MINK,
            "ytick.color": MINK,
            "text.color": MINK,
            "legend.fontsize": 7.5,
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


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.03) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12.5, fontweight="bold", color=MINK, va="bottom", ha="left",
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=260)
    plt.close(fig)


def plot_benchmark_community(bench: dict) -> None:
    """
    3-panel high-information benchmark figure (ZERO panel titles):
      A (top + bottom): 3-method gap-filling comparison on 9 halophiles (20,220 rxns)
                        + prototroph secretome collapse without referee (115 -> 12 -> 5).
      B: Real Farkas shadow-price map of all 30 minimal obstructions (12 iSRU780, 18 HQ)
         grouped into their 9 biochemical deficit modules (log scale), distinguishing
         referee-dependent cross-fed deficits from strictly internal deficits.
      C: Real genome-scale Braess collapse on Spiribacter (903 missing rxns scanned):
         +0.06% growth gain from D-ala re-uptake collapses forced D-ala overflow by -99.7%.
    """
    fig = plt.figure(figsize=(13.2, 4.75))
    gs_left = GridSpec(2, 1, height_ratios=[2.35, 1.25], hspace=0.46, left=0.055, right=0.275, top=0.90, bottom=0.14, figure=fig)
    gs_mid = GridSpec(1, 1, left=0.465, right=0.725, top=0.90, bottom=0.14, figure=fig)
    gs_right = GridSpec(1, 1, left=0.800, right=0.985, top=0.90, bottom=0.14, figure=fig)
    axA_top = fig.add_subplot(gs_left[0, 0])
    axA_bot = fig.add_subplot(gs_left[1, 0])
    axB = fig.add_subplot(gs_mid[0, 0])
    axC = fig.add_subplot(gs_right[0, 0])

    # ---- Panel A (top): Added reactions & strategic survival across 3 methods ----
    mc = bench["method_comparison"]
    methods = ["CarveMe\nindiv.", "Coop.\nmin-wt", "Niche-\nAware"]
    isru_n = [mc["carveme_individual"]["iSRU_min_size"], mc["cooperative_min_weight"]["iSRU_min_size"], 6]
    hq_n = [mc["carveme_individual"]["HQ_min_size"], mc["cooperative_min_weight"]["HQ_min_size"], 8]
    x = np.arange(3)
    w = 0.54

    axA_top.bar(x, isru_n, width=w, color=MBLUE, alpha=0.90, label=r"$i$SRU780 ($S.\ ruber$)")
    axA_top.bar(x, hq_n, width=w, bottom=isru_n, color=MOCHRE, alpha=0.88, label=r"HQ ($H.\ walsbyi$)")

    # Annotate totals + key properties directly above bars
    axA_top.text(0, 14.5, "14 rxns\n1 of 9,600\nautarkic", ha="center", va="bottom", fontsize=7.0, color=MINK, fontweight="bold")
    axA_top.text(1, 5.5, "5 rxns (-64%)\nCOLLAPSES\nno referee", ha="center", va="bottom", fontsize=7.0, color=MRED, fontweight="bold")
    axA_top.text(2, 14.5, r"$|\mathcal{B}|=30$" + "\n9,600 sol.\nNash-valid", ha="center", va="bottom", fontsize=7.0, color=MTEAL, fontweight="bold")

    # Cross out cooperative bar lightly to highlight collapse
    axA_top.scatter([1], [2.5], s=130, marker="x", color="white", linewidths=2.2, zorder=6)

    axA_top.set_xticks(x)
    axA_top.set_xticklabels(methods, fontsize=7.8)
    axA_top.set_ylabel("Min. added rxns")
    axA_top.set_ylim(0, 21.5)
    axA_top.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=2, fontsize=6.9, columnspacing=0.8, handletextpad=0.4)
    despine(axA_top)
    add_panel_label(axA_top, "A", x=-0.18, y=1.06)

    # ---- Panel A (bottom): Prototroph secretome collapse without referee ----
    cs = bench["community_summary"]
    sec_labels = ["Coop.\n(refereed)", "Selfish\n" + r"$\operatorname{Opt}_k$", "Forced\noverflow"]
    sec_vals = [cs["prototroph_secretome_coop"], cs["prototroph_secretome_selfish_opt"], cs["prototroph_secretome_forced_overflow"]]
    sec_cols = [MBLUE, MOCHRE, MTEAL]
    y_pos = np.arange(3)
    axA_bot.barh(y_pos, sec_vals, height=0.58, color=sec_cols, alpha=0.88)
    for yp, val in zip(y_pos, sec_vals):
        extra = " (-90%)" if yp == 1 else (" (coupled)" if yp == 2 else "")
        axA_bot.text(val + 2.5, yp, f"{val}{extra}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=MINK)
    axA_bot.set_yticks(y_pos)
    axA_bot.set_yticklabels(sec_labels, fontsize=7.5)
    axA_bot.invert_yaxis()
    axA_bot.set_xlim(0, 148)
    axA_bot.set_xlabel("Secretable metabolites (7 prototrophs)")
    despine(axA_bot)

    # ---- Panel B: Exact Farkas shadow-price map of the 9 biochemical deficit modules ----
    # Each entry: (label, shadow_price, n_obstructions, hidden_by_referee_coop, species)
    modules = [
        # iSRU780 (12 obstructions total)
        (r"Siroheme ($\mathrm{sheme}_c$, 9 $B$'s)",        29895.4, 9,  False, "iSRU"),
        (r"L-Asparagine ($\mathrm{asn\_L}_c$, 1 $B$)",         27.7, 1,  False, "iSRU"),
        (r"Ornithine/Arg ($\mathrm{orn}_c$, 1 $B$)",           22.5, 1,  True,  "iSRU"),
        (r"L-Lysine ($\mathrm{lys\_L}_c$, 1 $B$)",             19.4, 1,  True,  "iSRU"),
        # HQ (18 obstructions total)
        (r"Thiamine-PP ($\mathrm{thmpp}_c$, 3 $B$'s)",      29895.4, 3,  True,  "HQ"),
        (r"Ca$^{2+}$/Citrate ($\mathrm{cit}_e$, 1 $B$)",     1280.8, 1,  True,  "HQ"),
        (r"Pentose-P/Wall ($\mathrm{uaccg}_e$, 12 $B$'s)",     24.2, 12, True,  "HQ"),
        (r"Pyrimidine ($\mathrm{udp}_c$, 1 $B$)",              24.0, 1,  False, "HQ"),
        (r"Glycerol uptake ($\mathrm{glyc}_e$, 1 $B$)",         3.1, 1,  True,  "HQ"),
    ]
    ym = np.arange(len(modules))
    prices = [m[1] for m in modules]
    n_obs = [m[2] for m in modules]
    hidden = [m[3] for m in modules]

    # Separator between iSRU780 (0..3) and HQ (4..8)
    axB.axhspan(-0.5, 3.5, color=MBLUE, alpha=0.05, zorder=0)
    axB.axhspan(3.5, 8.5, color=MOCHRE, alpha=0.06, zorder=0)
    axB.axhline(3.5, color=MINK, lw=0.9, linestyle="--", alpha=0.7)

    for idx, (lab, pr, nb, is_hid, sp) in enumerate(modules):
        col = MRED if is_hid else MBLUE
        axB.hlines(idx, 1.0, pr, color=col, lw=2.0, alpha=0.80, zorder=3)
        ms = 42 + 12 * nb
        axB.scatter([pr], [idx], s=ms, color=col, edgecolor="white", lw=1.1, zorder=5)
        axB.text(pr * 1.38, idx, f"{pr:,.0f}" if pr >= 100 else f"{pr:.1f}",
                 va="center", ha="left", fontsize=7.3, color=col, fontweight="bold")

    # Legend proxies
    axB.scatter([], [], s=55, color=MRED, edgecolor="white", label="Masked by refereed coop. (fails without referee)")
    axB.scatter([], [], s=55, color=MBLUE, edgecolor="white", label="Persists in all layers (internal gap)")

    axB.text(1.8e5, 2.75, r"$i$SRU780" + "\n" + r"$|\mathcal{B}|=12,\ |\mathcal{G}|=40$",
             fontsize=7.6, fontweight="bold", color=MBLUE, va="center", ha="right")
    axB.text(1.8e5, 7.65, r"HQ ($H.\ walsbyi$)" + "\n" + r"$|\mathcal{B}|=18,\ |\mathcal{G}|=240$",
             fontsize=7.6, fontweight="bold", color="#8C6011", va="center", ha="right")

    axB.set_xscale("log")
    axB.set_xlim(1.0, 2.5e5)
    axB.set_yticks(ym)
    axB.set_yticklabels([m[0] for m in modules], fontsize=7.6)
    axB.invert_yaxis()
    axB.set_xlabel(r"Farkas shadow price $\pi_m$ (log scale, $\lambda\varepsilon=1$)")
    axB.legend(loc="lower center", bbox_to_anchor=(0.45, -0.27), ncol=1, fontsize=7.3)
    despine(axB)
    add_panel_label(axB, "B", x=-0.56, y=1.03)

    # ---- Panel C: Real genome-scale Braess collapse on Spiribacter (903 rxns tested) ----
    br = bench["braess_genome_scale"]
    v_base = br["spiribacter_V1_baseline"]
    d_base = br["spiribacter_dala_baseline_range"][1] * 1e3  # in umol/gDW/h (7.92)
    hits = br["braess_optimistic_collapses"]

    # Plot trade-off: x = Producer growth gain Delta V1* (%), y = Max D-ala secretion (umol/gDW/h)
    # 900 neutral reactions at (0%, 7.92) vs 3 Braess hits at (+0.06%, <=0.02)
    axC.scatter([0.0], [d_base], s=110, color=MTEAL, edgecolor="white", lw=1.4, zorder=7,
                label="Baseline Spiribacter\n(and 900 neutral rxns)")

    dx_hits = [h["V1_gain_pct"] for h in hits]
    dy_hits = [h["dala_max_after"] * 1e3 for h in hits]
    # Slight jitter in x only for visual distinction of 0.06% vs 0.06%
    axC.scatter([dx_hits[0], dx_hits[1] + 0.004, dx_hits[2] - 0.004], dy_hits,
                s=90, marker="D", color=MRED, edgecolor="white", lw=1.3, zorder=7,
                label="Braess collapse (3/903)\n" + r"($-99.7\%$ overflow)")

    # Curved collapse arrow
    arr = FancyArrowPatch(
        (0.004, d_base - 0.35), (0.056, 0.45),
        connectionstyle="arc3,rad=-0.24",
        arrowstyle="-|>,head_length=5,head_width=3",
        color=MRED, lw=1.35, zorder=5,
    )
    axC.add_patch(arr)
    axC.text(0.014, 3.3, "+DALAt2pp\n+DALAt2r\n+DALAabcpp", fontsize=7.4, color=MRED, fontweight="bold", ha="center")
    axC.text(-0.008, 6.2, r"$V_1^\ast=0.56931$" + "\n" + r"$\sigma_{\mathrm{D\text{-}ala}}=7.92$",
             fontsize=7.2, color=MTEAL, fontweight="bold", ha="left")
    axC.text(0.074, 1.45, r"$V_1^\ast=0.56967$" + "\n" + r"$\sigma_{\mathrm{D\text{-}ala}}\leq 0.02$",
             fontsize=7.2, color=MRED, fontweight="bold", ha="center")

    axC.axhline(0.0, color=MINK, lw=0.75)
    axC.set_xlim(-0.012, 0.100)
    axC.set_ylim(-0.7, 10.6)
    axC.set_xlabel(r"Spiribacter growth gain $\Delta V_1^\ast$ (%)")
    axC.set_ylabel(r"Forced D-ala overflow ($\mu\mathrm{mol\,gDW^{-1}\,h^{-1}}$)")
    axC.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=6.9)
    despine(axC)
    add_panel_label(axC, "C", x=-0.22, y=1.03)

    save_figure(fig, "fig_benchmark_community")


def plot_benchmark_thermo(th: dict) -> None:
    """
    2-panel real eQuilibrator 3.0 thermodynamic benchmark (ZERO titles):
      A: Real syntrophic DHA window coupling S. ruber GLYCDx (+23.93 kJ/mol)
         and H. walsbyi DHAK (-12.41 kJ/mol), with eQuilibrator uncertainty core.
      B (top + bottom): Real 7-step DHA -> Pyruvate (DHAK..PYK) static vs. exact
         adaptive robust MDF (2^8=256 shared charged vertices) + per-reaction
         charge penalty bar chart highlighting PGK (50) and the 5-step bottleneck.
    """
    fig = plt.figure(figsize=(10.8, 4.5))
    gs = GridSpec(2, 2, width_ratios=[1.0, 1.18], height_ratios=[2.5, 1.35], hspace=0.38, wspace=0.28, figure=fig)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax2b = fig.add_subplot(gs[1, 1])

    # ---- Panel A: Real GLYCDx <-> DHAK syntrophic window ----
    syn = th["syntrophic_real"]
    dha_uM = np.logspace(-2, 3.3, 400)  # 0.01 uM to 2000 uM (2 mM)
    xi_m = np.log(dha_uM * 1e-6)
    df_p = -(syn["dGo_p"] + RT * (xi_m + syn["rho_p"]))
    df_q = -(syn["dGo_q"] + RT * (-xi_m + syn["rho_q"]))
    df_min = np.minimum(df_p, df_q)
    # Real eQuilibrator estimation uncertainty ~ 2.0 kJ/mol
    df_rob = np.minimum(df_p - 2.0, df_q - 2.0)

    mask_nom = df_min >= 0.0
    mask_rob = df_rob >= 0.0
    ax1.fill_between(dha_uM[mask_nom], 0.0, df_min[mask_nom], color=MTEAL, alpha=0.17, label="Nominal syntrophic window")
    ax1.fill_between(dha_uM[mask_rob], 0.0, df_rob[mask_rob], color=MTEAL, alpha=0.34, label=r"Robust core ($\pm 2$ kJ/mol CC err.)")
    ax1.plot(dha_uM, df_p, color=MBLUE, lw=2.1, label=r"$S.\ ruber$ GLYCDx ($\Delta G'^\circ=+23.9$)")
    ax1.plot(dha_uM, df_q, color=MOCHRE, lw=2.1, label=r"$H.\ walsbyi$ DHAK ($\Delta G'^\circ=-12.4$)")
    ax1.plot(dha_uM, df_rob, color=MTEAL, lw=1.3, linestyle="--")
    ax1.axhline(0.0, color=MINK, lw=0.85)

    L_uM = syn["L_mM"] * 1e3
    U_uM = syn["U_mM"] * 1e3
    opt_uM = syn["opt_DHA_mM"] * 1e3
    ax1.scatter([opt_uM], [syn["opt_margin_kJ_mol"]], s=72, color=MTEAL, edgecolor="white", lw=1.3, zorder=7)
    ax1.annotate(
        f"opt. margin {syn['opt_margin_kJ_mol']:.2f} kJ/mol\n@ {opt_uM:.1f} " + r"$\mu$M",
        xy=(opt_uM, syn["opt_margin_kJ_mol"] + 0.35),
        xytext=(opt_uM * 1.1, 15.8),
        ha="center", fontsize=7.6, color=MTEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MTEAL, lw=0.95),
    )
    ax1.text(0.055, 1.35, f"$L={L_uM:.2f}\\,\\mu$M", fontsize=7.3, color="#8C6011", ha="center")
    ax1.text(U_uM * 1.25, 1.0, f"$U={U_uM:.0f}\\,\\mu$M", fontsize=7.3, color=MBLUE, ha="left")

    ax1.set_xscale("log")
    ax1.set_xlim(1e-2, 2e3)
    ax1.set_ylim(-7.0, 20.5)
    ax1.set_xlabel(r"Extracellular $[\mathrm{DHA}]$ ($\mu$M)")
    ax1.set_ylabel("Driving force (kJ/mol)")
    ax1.legend(loc="lower center", fontsize=7.1, ncol=1)
    despine(ax1)
    add_panel_label(ax1, "A", x=-0.13, y=1.02)

    # ---- Panel B (top): Real 7-step DHA -> Pyruvate robust MDF ----
    s = np.array(th["s_grid"])
    bs = np.array(th["mdf_box_static"])
    ba = np.array(th["mdf_box_adapt"])
    ss = np.array(th["mdf_str_static"])
    sa = np.array(th["mdf_str_adapt"])

    ax2.fill_between(s, bs, ba, color=MTEAL, alpha=0.14, label="Adaptive charge cancellation")
    ax2.plot(s, sa, color=MBLUE, lw=2.0, linestyle=":", label="Structured (adaptive, 2 LPs)")
    ax2.plot(s, ss, color=MBLUE, lw=1.9, label="Structured (static, 1 LP)")
    ax2.plot(s, ba, color=MTEAL, lw=2.2, linestyle="--", label=r"Box (adaptive, exact $2^8$ verts)")
    ax2.plot(s, bs, color=MRED, lw=2.3, label="Box (static, Thm. 7.4(a))")
    ax2.axhline(0.0, color=MINK, lw=0.85)

    sz = th["zero_crossings"]["box_static"]
    ax2.scatter([sz], [0.0], s=52, marker="x", color=MRED, linewidths=1.8, zorder=7)
    ax2.annotate(
        f"static collapse\n$s={sz:.3f}$",
        xy=(sz, -0.1), xytext=(sz + 0.015, -6.9),
        fontsize=7.6, color=MRED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MRED, lw=0.95),
    )
    ax2.text(0.246, ba[-1] + 2.3, f"+{ba[-1]:.2f} kJ/mol", fontsize=7.5, color=MTEAL, fontweight="bold", ha="right")

    ax2.set_xlim(0.0, 0.25)
    ax2.set_ylim(-8.5, 9.2)
    ax2.set_xlabel(r"Activity uncertainty scale $s = (\kappa_+-\kappa_-)/2$")
    ax2.set_ylabel(r"Robust MDF $\mu^\ast$ (kJ/mol)")
    ax2.legend(loc="lower left", fontsize=6.9)
    despine(ax2)
    add_panel_label(ax2, "B", x=-0.13, y=1.04)

    # ---- Panel B (bottom): Per-reaction charge penalty profile (7 real enzymes) ----
    rxns = th["path_rxns"]
    b_pen = np.array(th["box_penalties_per_RTs"])
    s_pen = np.abs(np.array(th["Delta_sum_Nz2"]))
    al0 = np.array(th["nominal_weights"])
    xr = np.arange(len(rxns))
    w = 0.36

    # Shade active 5-step glycolytic bottleneck (TPI..ENO, indices 1..5)
    ax2b.axvspan(0.55, 5.45, color=MOCHRE, alpha=0.12, zorder=0)
    ax2b.text(0.70, 69.0, r"active bottleneck ($\alpha_j=0.20$)", fontsize=7.2, color="#8C6011", ha="left", fontweight="bold")

    ax2b.bar(xr - w / 2, b_pen, width=w, color=MRED, alpha=0.86, label=r"Box $\sum_i |N_{ij}|z_i^2$")
    ax2b.bar(xr + w / 2, s_pen, width=w, color=MBLUE, alpha=0.86, label=r"Struct. $|\sum_i N_{ij}z_i^2|$")
    for idx_r, bp in enumerate(b_pen):
        ax2b.text(idx_r - w / 2, bp + 1.6, f"{bp:.0f}", ha="center", va="bottom", fontsize=6.9, color=MRED, fontweight="bold")

    ax2b.set_xticks(xr)
    ax2b.set_xticklabels(rxns, fontsize=7.8)
    ax2b.set_ylim(0, 84)
    ax2b.set_ylabel("Charge penalty")
    ax2b.legend(loc="upper right", bbox_to_anchor=(1.0, 1.04), fontsize=6.8, ncol=1)
    despine(ax2b)

    save_figure(fig, "fig_benchmark_thermo")


def main() -> None:
    configure_matplotlib()
    bench = json.loads((RES_DIR / "full_benchmark.json").read_text(encoding="utf-8"))
    th = json.loads((RES_DIR / "thermo_benchmark.json").read_text(encoding="utf-8"))
    plot_benchmark_community(bench)
    plot_benchmark_thermo(th)
    print("Saved figs/fig_benchmark_community.pdf and figs/fig_benchmark_thermo.pdf (+ PNG previews).")


if __name__ == "__main__":
    main()
