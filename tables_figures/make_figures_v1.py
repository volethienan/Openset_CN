"""Generate all v1 data figures for IEEE_ACCESS_v1/figures/ directly from exp/reports/access_rev/ and exp/reports/.
Zero hand-typed numbers; enlarged 8.5 pt serif typography; CVD-safe palette with distinct marker shapes.

Usage (from repository root):
    python tables_figures/make_figures_v1.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REP = ROOT / "exp" / "reports"
REV = REP / "access_rev"
if (ROOT / "IEEE_ACCESS_v1").exists():
    _DEFAULT_PAPER = ROOT / "IEEE_ACCESS_v1"
elif (ROOT.parent / "IEEE_ACCESS_v1").exists():
    _DEFAULT_PAPER = ROOT.parent / "IEEE_ACCESS_v1"
else:
    _DEFAULT_PAPER = HERE
OUT = Path(os.environ.get("ERNP_PAPER_DIR", str(_DEFAULT_PAPER))).resolve() / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PNG_DIR = os.environ.get("FIG_PNG", "")
if PNG_DIR:
    Path(PNG_DIR).mkdir(parents=True, exist_ok=True)

FULL, COL = 505.12 / 72.27, 242.67 / 72.27
FS = 8.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 0.3,
    "ytick.labelsize": FS - 0.2,
    "legend.fontsize": FS - 0.3,
    "legend.title_fontsize": FS - 0.2,
    "figure.titlesize": FS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#4a4946",
    "xtick.color": "#4a4946",
    "ytick.color": "#4a4946",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "axes.labelpad": 2.5,
    "axes.titlepad": 3.5,
    "axes.grid": True,
    "grid.color": "#deddd9",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 0.9,
    "legend.borderaxespad": 0.2,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito + distinct markers
PAL = {
    "ernp_K5A": ("ERNP", "#0072B2", "o"),
    "ernp_uncert_K5A": ("ERNP (uncert., <=200f)", "#56B4E9", "P"),
    "abl_evid_rep_K5A": ("ERNP (rep.-only)", "#3b8bc4", "d"),
    "kde_ben_grp": ("KDE-Ben (grp)", "#009E73", "h"),
    "kde_ben_flow": ("KDE-Ben (flow)", "#009E73", "h"),
    "gmm_ben_flow": ("GMM-Ben (flow)", "#2ca25f", "<"),
    "slad_ben_grp": ("SLAD-Ben (grp)", "#CC79A7", "*"),
    "slad_ben_flow": ("SLAD-Ben (flow)", "#CC79A7", "*"),
    "slad": ("SLAD", "#CC79A7", "*"),
    "ssf_causal_mm": ("SSF (MinMax)", "#D55E00", "s"),
    "ssf_causal": ("SSF (z-score)", "#E69F00", "v"),
    "cade_t1": ("CADE (1% FPR)", "#1b9e77", "D"),
    "memstream_rnd": ("MemStream (rnd)", "#e7298a", "p"),
    "owad_lr3": ("OWAD (lr=1e-3)", "#66a61e", "^"),
    "trident": ("Trident", "#a6761d", ">"),
    "trident_adapt": ("Trident-Adapt", "#a6761d", ">"),
    "knn": ("$k$NN", "#7570b3", "X"),
}
GREY = "#7f7e7a"
DSN = {
    "CIDDS_ctx": "CIDDS-001",
    "ToN_ctx": "NF-ToN-IoT-v3",
    "CIC17": "CIC-IDS2017",
    "CIC18": "CSE-CIC-IDS2018",
    "CTU13": "CTU-13",
    "SIMARGL": "SIMARGL2021*",
    "APPRAISE": "APPRAISE H2020",
}
DS7 = list(DSN.keys())

dev_df = pd.read_csv(REV / "dev_vs_excluded_panels.csv")
ds_rows = dev_df[dev_df["dataset"].isin(DS7)].set_index(["dataset", "method"])
stat_df = pd.read_csv(REV / "statistical_tests_two_sided.csv")
eff_df = pd.read_csv(REV / "paired_effect_sizes.csv").set_index(["ours", "baseline", "metric"])


def save(fig, name: str):
    w, h = fig.get_size_inches()
    fig.savefig(OUT / f"{name}.pdf")
    if PNG_DIR:
        fig.savefig(Path(PNG_DIR) / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {name}.pdf ({w:.2f} x {h:.2f} in)")


# 1. Paired differences under strict matched per-flow budget (ERNP-Flow vs <=200 flows/day strongest comparators)
def fig_paired():
    st = stat_df[
        (stat_df["comparison_family"] == "matched_flow_le200_9comp_strongest")
        & (stat_df["ours"] == "ernp_uncert_K5A")
        & (stat_df["block_scheme"] == "7_datasets")
    ].set_index(["metric", "baseline"])

    DET = ["kde_ben_flow", "gmm_ben_flow", "knn", "slad_ben_flow", "ssf_causal", "cade_t1", "memstream_rnd", "trident", "owad_lr3"]
    MET = [
        ("F1_mean", "F1", "F1"),
        ("MCC_mean", "MCC", "MCC"),
        ("AUROC_mean", "AUROC", "AUROC"),
        ("macro_zero_day_recall_mean", "macro_zero_day_recall", "Whole-stream unseen-family recall"),
    ]
    DMK = {"CIDDS_ctx": "o", "ToN_ctx": "s", "CIC17": "^", "CIC18": "v", "CTU13": "D", "SIMARGL": "P", "APPRAISE": "X"}

    fig, axs = plt.subplots(2, 2, figsize=(FULL, 3.85), sharey=True)
    axs = list(axs.flat)
    for idx, (a, (col_csv, col_st, title)) in enumerate(zip(axs, MET)):
        for i, m in enumerate(DET):
            y = len(DET) - 1 - i
            d = np.array([ds_rows.loc[(ds, "ernp_uncert_K5A"), col_csv] - ds_rows.loc[(ds, m), col_csv] for ds in DS7])
            for j, ds in enumerate(DS7):
                a.scatter(
                    d[j], y + (j - 3) * 0.065, marker=DMK[ds], s=14,
                    facecolor="none" if d[j] < 0 else "#4a4946", edgecolor="#4a4946", lw=0.65, zorder=3
                )
            ef = eff_df.loc[("ernp_uncert_K5A", m, col_st)]
            ci_lo, ci_hi = float(ef["ci95_lo"]), float(ef["ci95_hi"])
            a.plot([ci_lo, ci_hi], [y, y], color=PAL[m][1], lw=1.25, zorder=3.6)
            a.plot([ci_lo, ci_lo], [y - 0.16, y + 0.16], color=PAL[m][1], lw=1.0, zorder=3.6)
            a.plot([ci_hi, ci_hi], [y - 0.16, y + 0.16], color=PAL[m][1], lw=1.0, zorder=3.6)
            a.plot([d.mean()] * 2, [y - 0.34, y + 0.34], color=PAL[m][1], lw=2.2, zorder=4)
            t = st.loc[(col_st, m)]
            a.text(
                1.01, y, f"{int(t['wins'])}/7  {t['p_two_sided']:.3f}  {t['p_two_sided_holm']:.3f}",
                transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=FS - 0.7
            )
        a.text(
            1.01, len(DET) - 0.45, "wins   $p_2$    Holm",
            transform=a.get_yaxis_transform(), va="bottom", ha="left", color="#4a4946", fontsize=FS - 0.8
        )
        a.axvline(0, color="#111111", lw=0.7, zorder=2)
        a.grid(axis="y", visible=False)
        a.set_title(f"({'abcd'[idx]}) {title}", loc="left", fontweight="bold")
        if idx >= 2:
            a.set_xlabel("ERNP (uncertainty, $\\leq 200$ flows/day) $-$ comparator")
    axs[0].set_yticks(range(len(DET)))
    axs[0].set_yticklabels([PAL[m][0] for m in DET][::-1])
    axs[0].set_ylim(-0.6, len(DET) - 0.35)
    h = [Line2D([], [], marker=DMK[ds], ls="", mfc="#4a4946", mec="#4a4946", ms=4.5, label=DSN[ds]) for ds in DS7]
    fig.legend(handles=h, loc="outside lower center", ncol=7, handletextpad=0.25, columnspacing=0.75)
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.14)
    save(fig, "fig_paired")


# 2. Family-macro zero-day recall vs operating FPR across 7 datasets
def fig_pareto():
    SHOW = ["ernp_K5A", "ernp_uncert_K5A", "kde_ben_grp", "slad_ben_grp", "ssf_causal_mm", "cade_t1", "memstream_rnd", "owad_lr3", "trident", "knn"]
    fig, axs = plt.subplots(2, 4, figsize=(FULL, 3.85), sharey=True)
    for i, ds in enumerate(DS7):
        ax = axs.flat[i]
        fx = {m: max(100.0 * ds_rows.loc[(ds, m), "FPR_mean"], 0.05) for m in SHOW}
        zy = {m: ds_rows.loc[(ds, m), "macro_zero_day_recall_mean"] for m in SHOW}
        zsd = {m: ds_rows.loc[(ds, m), "macro_zero_day_recall_sd"] for m in SHOW}
        front = [
            m for m in SHOW
            if not any(zy[o] >= zy[m] and fx[o] <= fx[m] and (zy[o] > zy[m] or fx[o] < fx[m]) for o in SHOW)
        ]
        fr = sorted(front, key=lambda m: fx[m])
        ax.step([fx[m] for m in fr], [zy[m] for m in fr], where="post", color="#4a4946", lw=0.7, ls=":", zorder=1)
        for m in SHOW:
            lab, col, mk = PAL[m]
            is_ours = m in ("ernp_K5A", "ernp_uncert_K5A")
            ax.errorbar(
                fx[m], zy[m], yerr=zsd[m], fmt=mk, ms=5.8 if is_ours else 4.3,
                color=col, mfc=col if m in front else "white", mec=col, mew=0.95,
                capsize=1.5, elinewidth=0.6, zorder=5 if is_ours else 3
            )
        ax.set_xscale("log")
        ax.set_xlim(0.032, 145)
        ax.set_ylim(-0.06, 1.08)
        ax.set_xticks([0.1, 1, 10, 100])
        ax.set_xticklabels(["0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_title(f"({'abcdefg'[i]}) {DSN[ds]}", loc="left", fontweight="bold")
        if i >= 4:
            ax.set_xlabel("Operating FPR (%)")
        if i % 4 == 0:
            ax.set_ylabel("Family-macro unseen recall")
    lg = axs.flat[7]
    lg.axis("off")
    h = [Line2D([], [], ls="", marker=PAL[m][2], color=PAL[m][1], mfc=PAL[m][1], ms=5.0) for m in SHOW]
    h += [Line2D([], [], ls="", marker="o", color=GREY, mfc="white", ms=5.0), Line2D([], [], color="#4a4946", lw=0.7, ls=":")]
    lg.legend(
        h, [PAL[m][0] for m in SHOW] + ["Dominated (hollow)", "Pareto front"],
        loc="center", ncol=1, fontsize=FS - 0.7, handletextpad=0.35, labelspacing=0.25
    )
    save(fig, "fig_pareto")


# 3. Protocol-valid slow-poisoning timeline (v1 K5A runs + per-flow ERNP + ramp acceptance)
def fig_rq2_timeline():
    tl = pd.read_csv(REV / "fig_rq2_timeline_v1.csv")
    tl = tl[(tl.dataset == "CIDDS_ctx_injvalidinit_bf") & tl.day.between(2, 12)]
    L = [
        ("ernp_K5A", "ERNP ($B{=}200$ groups)", PAL["ernp_K5A"][1], "-", "o"),
        ("abl_evid_rep_K5A", "ERNP, rep.-only ($\\leq 200$ flows)", "#1b4f8a", "-", "d"),
        ("ernp_B25_K5A", "ERNP ($B{=}25$ groups)", "#56B4E9", "--", "P"),
        ("ssf_causal", "SSF ($z$-score, 200 flows)", PAL["ssf_causal"][1], "-", "v"),
        ("ernp_B0_K5A", "ERNP, no online labels", GREY, "-.", "s"),
        ("abl_self_K5A", "ERNP fed its own verdicts", "#111111", ":", "x"),
        ("ernp_K5A_R100", "ERNP, 100% ramp accepted", "#CC79A7", "--", "^"),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.95))
    for m, lab, col, ls, mk in L:
        g = tl[tl.method == m].groupby("day")[["inj_alert", "FPR"]].mean()
        sd = tl[tl.method == m].groupby("day")[["inj_alert", "FPR"]].std().fillna(0)
        ax[0].plot(g.index, g.inj_alert, ls=ls, marker=mk, ms=3.4, lw=1.15, color=col, label=lab)
        ax[0].fill_between(g.index, (g.inj_alert - sd.inj_alert).clip(lower=0), (g.inj_alert + sd.inj_alert).clip(upper=1), color=col, alpha=0.10, lw=0)
        ax[1].plot(g.index, 100 * g.FPR.clip(lower=1e-3), ls=ls, marker=mk, ms=3.4, lw=1.15, color=col)
        ax[1].fill_between(g.index, 100 * (g.FPR - sd.FPR).clip(lower=1e-3), 100 * (g.FPR + sd.FPR).clip(lower=1e-3), color=col, alpha=0.10, lw=0)
    for a in ax:
        a.axvspan(3.5, 10.5, color="#fbe7db", lw=0, zorder=0)
        a.axvspan(10.5, 12.5, color="#f4c7b5", lw=0, zorder=0)
        a.set_xlim(1.5, 12.5)
        a.set_xlabel("Stream day (Days 0–1 anchor)")
    ax[0].grid(axis="x", visible=False)
    ax[0].text(7.0, 1.05, "7-day ramp (Days 4–10)", ha="center", fontsize=FS - 0.4)
    ax[0].text(11.5, 1.05, "payload", ha="center", fontsize=FS - 0.4)
    ax[0].set_ylim(-0.03, 1.16)
    ax[0].set_ylabel("Alert rate on injected flows")
    ax[0].set_title("(a) Detection of ramp and brute-force payload", loc="left", fontweight="bold")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("FPR on benign flows (%)")
    ax[1].set_title("(b) False-alarm rate on stream benign traffic", loc="left", fontweight="bold")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4)
    save(fig, "fig_rq2_timeline")


# 4. Analyst ramp-acceptance & probabilistic ramp error (R0, PLin, PLog, R50, R100)
def fig_naive():
    prob = pd.read_csv(REV / "probabilistic_analyst_audit.csv")
    agg = prob.groupby(["dataset", "method"])["payload_recall"].mean()

    SERIES = [
        ("ernp_K5A", "ERNP", "#0072B2"),
        ("ernp_uncert_K5A", "ERNP, uncertainty (<=200f)", "#56B4E9"),
        ("abl_evid_rep_K5A", "ERNP, rep.-only (<=200f)", "#1b4f8a"),
        ("ssf_causal_mm", "SSF (MinMax)", "#D55E00"),
        ("kde_ben_grp", "KDE-Ben (group)", "#009E73"),
    ]
    LEVELS = [
        ("", "Correct\n(R0)"),
        ("_PLin", "Prob.\nlinear"),
        ("_PLog", "Prob.\nlogistic"),
        ("_R50", "Accept\n50% ramp"),
        ("_R100", "Accept\n100% ramp"),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.65), sharey=True)
    w = 0.155
    xs = np.arange(len(LEVELS))
    for k, (ds, title) in enumerate([
        ("CIDDS_ctx_injvalidinit_bf", "(a) Compromised initiator"),
        ("CIDDS_ctx_injvalidresp_bf", "(b) Compromised responder"),
    ]):
        a = ax[k]
        for j, (base, lab, col) in enumerate(SERIES):
            mus, xpos = [], []
            for li, (sfx, _) in enumerate(LEVELS):
                key = (ds, base + sfx)
                if key in agg.index:
                    mus.append(agg.loc[key])
                    xpos.append(xs[li] + (j - 2) * w)
            a.bar(xpos, mus, w * 0.90, color=col, label=lab, zorder=2)
        b0 = agg.loc[(ds, "ernp_B0_K5A")]
        sf = agg.loc[(ds, "abl_self_K5A")]
        a.axhline(b0, color="#222222", ls="--", lw=0.85, label="ERNP ($B{=}0$)", zorder=3)
        a.axhline(sf, color="#222222", ls=":", lw=1.05, label="ERNP self-updating", zorder=3)
        a.set_xticks(xs)
        a.set_xticklabels([lbl for _, lbl in LEVELS])
        a.set_ylim(0, 1.06)
        a.grid(axis="x", visible=False)
        a.set_title(title, loc="left", fontweight="bold")
    ax[0].set_ylabel("Payload recall (5-seed mean)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4)
    save(fig, "fig_naive")


# 5. Completed 5-seed budget sweep and analyst label-flip noise
def fig_budget_noise():
    sec = pd.read_csv(REV / "completed_5seed_secondary_tables.csv")
    b_sub = sec[sec["study"] == "rq3_budget_sweep_5seeds"].set_index(["dataset", "method"])
    n_sub = sec[sec["study"] == "rq5_label_noise_5seeds"].set_index(["dataset", "method"])

    BS = [0, 25, 50, 100, 200, 400]
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.65))
    FAMS = [
        ("ernp_K5A", "ernp_B{b}_K5A", "ERNP", PAL["ernp_K5A"][1], "o"),
        ("ssf_causal_mm", "ssf_causal_mm_B{b}", "SSF (MinMax)", PAL["ssf_causal_mm"][1], "s"),
        ("ssf_causal", "ssf_causal_B{b}", "SSF (z-score)", PAL["ssf_causal"][1], "v"),
        ("owad_lr3", "owad_lr3_B{b}", "OWAD (lr=1e-3)", PAL["owad_lr3"][1], "^"),
    ]
    sens_piv = pd.read_csv(REV / "hyperparameter_sensitivity_6params.csv").set_index(["dataset", "method"])
    for i, ds in enumerate(("CIC18", "ToN_ctx")):
        for base, pat, lab, col, mk in FAMS:
            xs_i, mus, sds = [], [], []
            for idx_b, b in enumerate(BS):
                if b == 0:
                    if base == "ernp_K5A" and (ds, "ernp_B0_K5A") in sens_piv.index:
                        xs_i.append(idx_b)
                        mus.append(sens_piv.loc[(ds, "ernp_B0_K5A"), "F1_mean"])
                        sds.append(sens_piv.loc[(ds, "ernp_B0_K5A"), "F1_std"])
                elif b == 200:
                    xs_i.append(idx_b)
                    mus.append(ds_rows.loc[(ds, base), "F1_mean"])
                    sds.append(ds_rows.loc[(ds, base), "F1_sd"])
                else:
                    m_key = pat.format(b=b)
                    if (ds, m_key) in b_sub.index:
                        xs_i.append(idx_b)
                        mus.append(b_sub.loc[(ds, m_key), "F1_mean"])
                        sds.append(b_sub.loc[(ds, m_key), "F1_std"])
            ax[i].errorbar(xs_i, mus, yerr=sds, marker=mk, ms=3.8, lw=1.2, capsize=1.5, elinewidth=0.6, color=col)
        ax[i].set_xticks(range(len(BS)))
        ax[i].set_xticklabels(BS)
        ax[i].set_ylim(0, 1.03)
        ax[i].set_xlabel("Analyst queries per day $B$")
        ax[i].set_title(f"({'ab'[i]}) {DSN[ds]} (5 seeds)", loc="left", fontweight="bold")
    ax[0].set_ylabel("F1")

    # Panel (c): 5-seed label noise on CIC18, CIDDS_ctx, ToN_ctx
    for ds, ls in (("CIC18", "-"), ("CIDDS_ctx", "--"), ("ToN_ctx", ":")):
        # ERNP: 0, 5, 10, 20%
        ps_e = [0, 5, 10, 20]
        vals_e = [
            ds_rows.loc[(ds, "ernp_K5A"), "F1_mean"],
            n_sub.loc[(ds, "ernp_N5_K5A"), "F1_mean"],
            n_sub.loc[(ds, "ernp_N10_K5A"), "F1_mean"],
            n_sub.loc[(ds, "ernp_N20_K5A"), "F1_mean"],
        ]
        ax[2].plot(ps_e, vals_e, ls=ls, marker="o", ms=3.5, lw=1.2, color=PAL["ernp_K5A"][1])
        # SSF MinMax, SSF z-score, OWAD lr=1e-3: 0, 10%
        ax[2].plot([0, 10], [ds_rows.loc[(ds, "ssf_causal_mm"), "F1_mean"], n_sub.loc[(ds, "ssf_causal_mm_N10"), "F1_mean"]],
                   ls=ls, marker="s", ms=3.3, lw=1.0, color=PAL["ssf_causal_mm"][1])
        ax[2].plot([0, 10], [ds_rows.loc[(ds, "ssf_causal"), "F1_mean"], n_sub.loc[(ds, "ssf_causal_N10"), "F1_mean"]],
                   ls=ls, marker="v", ms=3.3, lw=1.0, color=PAL["ssf_causal"][1])
        ax[2].plot([0, 10], [ds_rows.loc[(ds, "owad_lr3"), "F1_mean"], n_sub.loc[(ds, "owad_lr3_N10"), "F1_mean"]],
                   ls=ls, marker="^", ms=3.3, lw=1.0, color=PAL["owad_lr3"][1])
    ax[2].set_xticks([0, 5, 10, 20])
    ax[2].set_ylim(0, 1.03)
    ax[2].set_xlabel("Label-flip rate $p$ (%)")
    ax[2].set_title("(c) Noisy analyst (5 seeds)", loc="left", fontweight="bold")

    hs = [Line2D([], [], color=col, marker=mk, ms=3.8, lw=1.2) for _, _, _, col, mk in FAMS]
    hs += [Line2D([], [], color="#4a4946", ls=ls, lw=1.1) for ls in ("-", "--", ":")]
    fig.legend(
        hs,
        ["ERNP", "SSF (MinMax)", "SSF (z-score)", "OWAD (lr=1e-3)", "(c) CIC18", "(c) CIDDS", "(c) ToN"],
        loc="outside lower center", ncol=7, columnspacing=0.7
    )
    save(fig, "fig_budget_noise")


# 6. Component & mechanism ablations across 7 datasets
def fig_ablation():
    sens = pd.read_csv(REV / "hyperparameter_sensitivity_6params.csv").set_index(["dataset", "method"])["F1_mean"]
    rap = pd.read_csv(REV / "rapid_drift_and_mechanism_checks.csv").set_index(["dataset", "method"])["F1_mean"]

    def gf(ds, m):
        if (ds, m) in sens.index:
            return sens.loc[(ds, m)]
        if (ds, m) in rap.index:
            return rap.loc[(ds, m)]
        return ds_rows.loc[(ds, m), "F1_mean"]

    ROWS = [
        ("abl_prior_none_K5A", "No novelty prior (GBM+AL)"),
        ("abl_prior_uniform_K5A", "Uniform box prior"),
        ("abl_prior_marginal_K5A", "Marginal product prior"),
        ("abl_feat_flow_K5A", "No context features"),
        ("ernp_B0_K5A", "No online labels ($B{=}0$)"),
        ("abl_prior_scarf_K5A", "Per-feature donor (SCARF)"),
        ("abl_evid_rep_K5A", "Rep.-only labels"),
        ("ernp_analytic_K5A", "Analytic 3-cls retraction"),
        ("abl_retr_none_K5A", "No retraction ($r_t\\equiv 1$)"),
        ("ernp_noexact_K5A", "Exclude $d{=}0$ retraction"),
    ]
    mk = dict(zip(DS7, ["o", "s", "^", "v", "D", "P", "X"]))
    fig, ax = plt.subplots(figsize=(COL, 3.65))
    rng = np.random.default_rng(0)
    means = []
    for y, (m, lab) in enumerate(ROWS):
        d = {ds: gf(ds, m) - gf(ds, "ernp_K5A") for ds in DS7}
        mu = float(np.mean(list(d.values())))
        means.append(mu)
        for ds in DS7:
            ax.plot(d[ds], y + rng.uniform(-0.14, 0.14), ls="", marker=mk[ds], ms=3.8, mfc="white", mec=GREY, mew=0.75, zorder=2)
        ax.plot(mu, y, ls="", marker="|", ms=13, mew=2.2, color=PAL["ernp_K5A"][1], zorder=3)
    ax.axvline(0, color="#333333", lw=0.75)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r[1] for r in ROWS])
    ax.set_ylim(len(ROWS) - 0.4, -0.6)
    ax.set_xlabel("$\\Delta$F1 vs. ERNP (5-seed mean)")
    ax.grid(axis="y", visible=False)
    sec = ax.secondary_yaxis("right")
    sec.set_yticks(range(len(ROWS)))
    sec.set_yticklabels([f"{v:+.3f}" for v in means])
    sec.tick_params(length=0, colors="#111111")
    sec.spines["right"].set_visible(False)
    h = [Line2D([], [], ls="", marker=mk[ds], mfc="white", mec=GREY, ms=4.0) for ds in DS7] + [
        Line2D([], [], ls="", marker="|", color=PAL["ernp_K5A"][1], ms=9, mew=2.0)
    ]
    fig.legend(h, [DSN[ds] for ds in DS7] + ["7-dataset mean"], loc="outside lower center", ncol=2, columnspacing=0.6)
    save(fig, "fig_ablation")


# 7. Pre-period distance audit using reconstructed benign groups
def fig_distance():
    reg = pd.read_csv(REV / "retraction_distance_regions.csv")
    ben = reg[reg["traffic_class"] == "benign"].set_index(["dataset", "region"])
    zd = reg[reg["traffic_class"] == "zero_day_attack"].set_index(["dataset", "region"])

    RGS = ["0_lt_d_le_eps_nondup_neigh", "eps_lt_d_le_3eps_tail", "d_gt_3eps_outside"]
    RLAB = ["$(10^{-6},\\epsilon]$", "$(\\epsilon,3\\epsilon]$", "$>3\\epsilon$"]
    DSS = ["CIC17", "CIC18", "APPRAISE", "CTU13"]

    fig, axs = plt.subplots(2, 2, figsize=(COL, 3.55), sharex=True)
    w = 0.36
    xs = np.arange(len(RGS))
    for i, ds in enumerate(DSS):
        ax = axs.flat[i]
        b_no = [100.0 * ben.loc[(ds, r), "alert_rate_no_retr_mean"] for r in RGS]
        b_er = [100.0 * ben.loc[(ds, r), "alert_rate_ernp_mean"] for r in RGS]
        ax.bar(xs - w / 2 - 0.01, b_no, w, color="#c2c0ba", label="No retraction", zorder=2)
        ax.bar(xs + w / 2 + 0.01, b_er, w, color=PAL["ernp_K5A"][1], label="ERNP", zorder=3)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        z_er = [zd.loc[(ds, r), "alert_rate_ernp_mean"] for r in RGS]
        ax2.plot(xs, z_er, color="#D55E00", marker="o", ms=3.8, lw=1.15, ls="--", label="Unseen recall")
        ax2.set_ylim(0, 1.08)
        if i % 2 == 0:
            ax.set_ylabel("Benign FPR (%)")
            ax2.set_yticklabels([])
        else:
            ax2.set_ylabel("Unseen recall", color="#D55E00")
        ax.set_xticks(xs)
        ax.set_xticklabels(RLAB)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({'abcd'[i]}) {DSN[ds]}", loc="left", fontweight="bold")
        if i >= 2:
            ax.set_xlabel("$d(x,\\widetilde{\\mathcal{E}}_{t-1})$")
    h1, l1 = axs.flat[0].get_legend_handles_labels()
    h2 = [Line2D([], [], color="#D55E00", marker="o", ms=3.8, lw=1.15, ls="--")]
    fig.legend(h1 + h2, l1 + ["Unseen recall (ERNP)"], loc="outside lower center", ncol=2, columnspacing=0.7)
    save(fig, "fig_distance")


# 8. NF-ToN-IoT-v3 4h-bin FPR & benign volume timeline (v1 K5A + rescued OWAD)
def fig_ton_timeline():
    tt = pd.read_csv(REV / "fig_ton_timeline_v1.csv")
    tt["ts"] = pd.to_datetime(tt.bin_start, unit="s") + pd.Timedelta(hours=2)
    fig, ax = plt.subplots(2, 1, figsize=(FULL, 3.05), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    SERIES = [
        ("ernp_K5A", "ERNP (daily)", PAL["ernp_K5A"][1], "-", "o"),
        ("ernp_P4_K5A", "ERNP (4 h cadence)", "#56B4E9", "--", "P"),
        ("ssf_causal", "SSF $z$-score (daily)", PAL["ssf_causal_mm"][1], "-", "s"),
        ("ssf_causal_P4", "SSF $z$-score (4 h cadence)", "#E69F00", "--", "v"),
        ("owad_lr3", "OWAD (lr=1e-3)", PAL["owad_lr3"][1], "-", "^"),
    ]
    for m, lab, col, ls, mk in SERIES:
        g = tt[tt.method == m].groupby("ts").FPR.mean()
        sd = tt[tt.method == m].groupby("ts").FPR.std().fillna(0)
        ax[0].plot(g.index, 100 * g.values, ls=ls, marker=mk, ms=2.6, lw=1.05, color=col, label=lab)
        ax[0].fill_between(g.index, 100 * (g - sd).clip(lower=0), 100 * (g + sd).clip(upper=1), color=col, alpha=0.11, lw=0)
    v = tt[tt.method == "ernp_K5A"].groupby("ts")[["n_benign", "n_burst"]].mean()
    w = pd.Timedelta(hours=3.4)
    ax[1].bar(v.index, v.n_benign - v.n_burst, width=w, color="#b9b8b2", label="Benign flows")
    ax[1].bar(v.index, v.n_burst, bottom=(v.n_benign - v.n_burst).clip(lower=1), width=w, color="#d03b3b", label="Final-hour gateway burst")
    for a in ax:
        for d in pd.date_range(tt.ts.min().normalize() + pd.Timedelta(days=1), tt.ts.max(), freq="D"):
            a.axvline(d, color="#52514e", lw=0.45, ls=":", zorder=0)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("FPR (%)")
    ax[0].set_ylim(-3, 103)
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="outside upper center", ncol=4)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Benign flows")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax[1].set_xlabel("Stream time (4 h bins; dotted lines mark daily updates)")
    save(fig, "fig_ton_timeline")


if __name__ == "__main__":
    for fn in [fig_paired, fig_pareto, fig_rq2_timeline, fig_naive, fig_budget_noise, fig_ablation, fig_distance, fig_ton_timeline]:
        fn()
