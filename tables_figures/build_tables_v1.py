"""Build all v1 revision LaTeX tables for main manuscript (IEEE_ACCESS_v1/tables/*.tex)
and Supplementary Material (IEEE_ACCESS_v1/supp_tables/*.tex + IEEE_ACCESS_v1/supplementary_v1.tex)
directly from saved experiment reports in exp/reports/access_rev/ and exp/reports/
(plus the v0 official-split CADE IDS2018 fidelity scalar 0.958 from exp/baselines/cade_port.py).

Usage (from repository root):
    python tables_figures/build_tables_v1.py
"""
from pathlib import Path
import os
import json
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if (ROOT / "IEEE_ACCESS_v1").exists():
    _DEFAULT_PAPER = ROOT / "IEEE_ACCESS_v1"
elif (ROOT.parent / "IEEE_ACCESS_v1").exists():
    _DEFAULT_PAPER = ROOT.parent / "IEEE_ACCESS_v1"
else:
    _DEFAULT_PAPER = HERE
PAPER = Path(os.environ.get("ERNP_PAPER_DIR", str(_DEFAULT_PAPER))).resolve()
OUT = PAPER / "tables"
SUPP = PAPER / "supp_tables"
OUT.mkdir(parents=True, exist_ok=True)
SUPP.mkdir(parents=True, exist_ok=True)

REP = ROOT / "exp" / "reports"
REV = REP / "access_rev"

DS7 = ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "CTU13", "SIMARGL", "APPRAISE"]
DSN = {
    "CIDDS_ctx": "CIDDS",
    "ToN_ctx": "ToN",
    "CIC17": "CIC17",
    "CIC18": "CIC18",
    "CTU13": "CTU-13",
    "SIMARGL": "SIMARGL$^*$",
    "APPRAISE": "APPRAISE",
}
DSN_LONG = {
    "CIDDS_ctx": "CIDDS-001",
    "ToN_ctx": "NF-ToN-IoT-v3",
    "CIC17": "CIC-IDS2017",
    "CIC18": "CSE-CIC-IDS2018",
    "CTU13": "CTU-13",
    "SIMARGL": "RoEduNet-SIMARGL2021$^*$",
    "APPRAISE": "APPRAISE H2020",
}

MNAME = {
    "ernp_K5A": r"\textbf{ERNP} ($B{=}200$ groups)",
    "ernp_benonly_K5A": r"ERNP, benign-only ($A_t{=}\emptyset$)",
    "kde_ben_grp": r"KDE-Ben (group)",
    "gmm_ben_grp": r"GMM-Ben (group)",
    "slad_ben_grp": r"SLAD-Ben (group)",
    "ssf_causal_mm_G": r"SSF, group labels (MinMax)",
    "ssf_causal_G": r"SSF, group labels ($z$-score)",
    "ernp_uncert_K5A": r"\textbf{ERNP, uncertainty} ($\le 200$ flows)",
    "abl_evid_rep_K5A": r"\textbf{ERNP, rep.-only} ($\le 200$ flows)",
    "ernp_B25_S200_K5A": r"ERNP ($B{=}25$, group prop.\ cap 200 flows/d)",
    "ernp_F200_K5A": r"ERNP ($B{=}200$, group prop.\ cap 200 flows/d)",
    "ernp_topal_K5A": r"ERNP, top-score (200 flows)",
    "ssf_causal_mm": r"SSF (MinMax, 200 flows)",
    "ssf_causal": r"SSF ($z$-score, 200 flows)",
    "ssf_causal_W20000": r"SSF ($z$-score, $W{=}20$k, uncapped)$^\dagger$",
    "ssf_causal_mm_W20000": r"SSF (MinMax, $W{=}20$k, uncapped)",
    "ssf_causal_mm_W20000_Bday": r"SSF (MinMax, $W{=}20$k, avg.\ 200/d)",
    "kde_ben_flow": r"KDE-Ben-Flow ($\le 200$)",
    "gmm_ben_flow": r"GMM-Ben-Flow ($\le 200$)",
    "slad_ben_flow": r"SLAD-Ben-Flow ($\le 200$)",
    "slad": r"SLAD (static)",
    "knn": r"$k$NN (static)",
    "cade_t1": r"CADE ($\tau$ at 1\% FPR)",
    "cade": r"CADE (MAD 3.5)",
    "ae_static": r"Autoencoder (static)",
    "owad_lr3": r"OWAD ($\mathrm{lr}{=}10^{-3}$, 200 flows)",
    "owad": r"OWAD ($\mathrm{lr}{=}10^{-5}$, 200 flows)",
    "memstream_rnd": r"MemStream (rand.\ mem.)",
    "memstream": r"MemStream (chron.\ mem.)",
    "gbm_al_uncert": r"GBM+AL-Flow (no prior, 200)",
    "abl_prior_none_K5A": r"GBM+AL-Group (no prior)",
    "abl_retr_none_K5A": r"ERNP (no retraction)",
    "trident": r"Trident (SPOT/EVT)",
    "trident_t1": r"Trident ($\tau$ at 1\% FPR)",
    "trident_adapt": r"Trident-Adapt (200 flows)",
    "iforest": r"Isolation Forest (static)",
}


def write_tab(folder: Path, fname: str, spec: str, header: str, rows: list[str]) -> None:
    content = (
        f"\\begin{{tabular}}{{{spec}}}\n"
        f"\\toprule\n"
        f"{header}\\\\\n"
        f"\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (folder / fname).write_text(content, encoding="utf-8")


# Load core CSVs
dev_df = pd.read_csv(REV / "dev_vs_excluded_panels.csv")
runs_df = pd.read_csv(REV / "baseline_before_after_runs.csv")
ds_rows = dev_df[dev_df["dataset"].isin(DS7)].set_index(["dataset", "method"])
sum_all = dev_df[dev_df["panel"] == "SUMMARY_ALL_7"].set_index("method")
sum_dev = dev_df[dev_df["panel"] == "SUMMARY_DEV_3"].set_index("method")
sum_exc = dev_df[dev_df["panel"] == "SUMMARY_EXCLUDED_4"].set_index("method")

la_df = pd.read_csv(REV / "label_accounting_audit.csv")
la_mean = la_df[la_df["dataset"].isin(DS7)].groupby("method", as_index=True).mean(numeric_only=True)

gp_df = pd.read_csv(REV / "group_purity_and_eps_audit.csv")
gp_ds = gp_df.groupby("dataset").agg(["mean", "std"])

early_df = pd.read_csv(REV / "early_slice_calibration.csv")

stat_df = pd.read_csv(REV / "statistical_tests_two_sided.csv")
eff_df = pd.read_csv(REV / "paired_effect_sizes.csv")
abl_test_df = pd.read_csv(REV / "ablation_tests_two_sided.csv")
sens_df = pd.read_csv(REV / "hyperparameter_sensitivity_6params.csv")
rapid_df = pd.read_csv(REV / "rapid_drift_and_mechanism_checks.csv")
real_df = pd.read_csv(REV / "realism_and_simargl_summary.csv")
ctu_df = pd.read_csv(REV / "ctu13_verified_normal_audit.csv").set_index("method")
op_df = pd.read_csv(REV / "operating_vs_retrospective_1fpr.csv")
pois_df = pd.read_csv(REV / "poisoning_and_camouflage_summary.csv")
prob_df = pd.read_csv(REV / "probabilistic_analyst_audit.csv")
retr_b_df = pd.read_csv(REV / "retraction_b25_b200.csv")
retr_reg_df = pd.read_csv(REV / "retraction_distance_regions.csv")
sec5_df = pd.read_csv(REV / "completed_5seed_secondary_tables.csv")
fam_df = pd.read_csv(REV / "per_family_detection.csv")
bench_df = pd.read_csv(REP / "benchmark_revision_summary.csv")
fid_json = json.loads((REP / "sota_fidelity.json").read_text(encoding="utf-8"))

# ==============================================================================
# MAIN TABLE 3: datasets_v1.tex (adds active/UTC stream days and bandwidth eps)
# ==============================================================================
ds_meta = [
    ("CIDDS_ctx", "CIDDS-001", "31.3M", "301k", 30, 3, 1, "26 / 26", "10.9"),
    ("ToN_ctx", "NF-ToN-IoT-v3", "27.5M", "301k", 62, 1, 8, "6 / 6", "53.6"),
    ("CIC17", "CIC-IDS2017", "2.1M", "301k", 100, 7, 8, "2 / 2", "36.3"),
    ("CIC18", "CSE-CIC-IDS2018", "63.2M", "402k", 100, 4, 10, "7 / 8$^\\dagger$", "4.0"),
    ("MID", "", "", "", 0, 0, 0, "", ""),
    ("CTU13", "CTU-13", "20.0M", "402k", 41, 1, 6, "8 / 8", "3.0"),
    ("SIMARGL", "RoEduNet-SIMARGL2021$^*$", "40.3M", "401k", 46, 1, 6, "3 / 3", "32.4"),
    ("APPRAISE", "APPRAISE H2020", "15.1M", "400k", 32, 1, 2, "69 / 69", "28.6"),
]
rows_ds = []
for item in ds_meta:
    if item[0] == "MID":
        rows_ds.append(r"\midrule")
        continue
    key, label, orig, fseed, nfeat, kfam, zfam, sdays, attpct = item
    eps_mu = gp_ds.loc[key, ("eps", "mean")]
    p0_u = 100.0 * gp_ds.loc[key, ("p0_unique_frac", "mean")]
    panel_tag = "Dev" if key in ("CIDDS_ctx", "ToN_ctx", "CIC18") else "Excl."
    rows_ds.append(
        f"{label} & {panel_tag} & {orig} & {fseed} & {nfeat} & {kfam} & {zfam} & {sdays} & {attpct} & "
        f"{eps_mu:.2f} & {p0_u:.1f}\\\\\n".rstrip()
    )
write_tab(
    OUT,
    "datasets_v1.tex",
    "llccccccccc",
    r"Dataset & Panel & Raw flows & Flows/seed & Feat. & Known & Unseen & Capture/UTC days & Attack \% & $\epsilon$ (mean) & Unique $P_0$ \%",
    rows_ds,
)

# ==============================================================================
# MAIN TABLE 4: fidelity_v1.tex (SOTA fidelity checks & strongest-valid rescue)
# ==============================================================================
def f3(v):
    return f"{float(v):.3f}"

ms_syn_pub = fid_json["MemStream"]["published_www22_table2_roc_auc"]["SYN"]
ms_syn_rep = fid_json["MemStream"]["syn_benchmark"]["reproduced"]["AUROC"]
ms_unsw_pub = fid_json["MemStream"]["published_www22_table2_roc_auc"]["UNSW-NB15"]
ms_unsw_rep = fid_json["MemStream"]["nids_benchmarks"]["UNSW-NB15"]["reproduced_roc_auc"]
ms_nsl_pub = fid_json["MemStream"]["published_www22_table2_roc_auc"]["NSL-KDD"]
ms_nsl_rep = fid_json["MemStream"]["nids_benchmarks"]["NSL-KDD"]["reproduced_roc_auc"]

ssf_unsw_pub = fid_json["SSF"]["published_table1_reference"]["UNSW-NB15"]["F1"]
ssf_unsw_rep = fid_json["SSF"]["unsw_continual_fidelity"]["after_continual_learning"]["F1"]
ssf_nsl_pub = fid_json["SSF"]["published_table1_reference"]["NSL-KDD"]["F1"]
ssf_nsl_rep = fid_json["SSF"]["nsl_continual_fidelity"]["after_continual_learning"]["F1"]

cade_inf_pub = fid_json["CADE"]["published_infiltration_reference"]["F1"]
cade_inf_rep = 0.958  # IDS2018 official split check; Hulk/Inf/SSH table3: 0.982/0.998/0.877
owad_pub = fid_json["OWAD"]["authors_notebook_reference"]["AUC@2011_after_OWAD"]
owad_rep = fid_json["OWAD"]["reproduced_auc"]["AUC@2011_after_OWAD"]
trid_kdd_auc = fid_json["Trident"]["kdd99_4class_demo"]["test_metrics"]["AUROC"]
trid_kdd_f1 = fid_json["Trident"]["kdd99_4class_demo"]["test_metrics"]["F1"]

rows_fid = [
    (
        r"SSF \cite{zhang2025ssf} & UNSW / NSL F1 & "
        f"{ssf_unsw_pub:.3f} / {ssf_nsl_pub:.3f} & {ssf_unsw_rep:.3f} / {ssf_nsl_rep:.3f} & "
        r"Authors' official preprocessing uses MinMax $[0,1]$ (fixes CIC17/ToN; $p{>}0.5$ misses 3\%-attack CTU-13) & "
        f"F1 {sum_all.loc['ssf_causal','F1_mean']:.3f}/{sum_all.loc['ssf_causal_mm','F1_mean']:.3f}; AUC {sum_all.loc['ssf_causal','AUROC_mean']:.3f}$\\to$\\textbf{{{sum_all.loc['ssf_causal_mm','AUROC_mean']:.3f}}}\\\\"
    ),
    (
        r"CADE \cite{yang2021cade} & IDS18 Inf.\ F1 & "
        f"{cade_inf_pub:.2f} & {cade_inf_rep:.3f} & "
        r"Fixed MAD$>3.5$ drifts to high FPR; anchor 1\% FPR $\tau$ stabilizes & "
        f"F1 {sum_all.loc['cade','F1_mean']:.3f} $\\to$ \\textbf{{{sum_all.loc['cade_t1','F1_mean']:.3f}}}\\\\"
    ),
    (
        r"OWAD \cite{han2023owad} & Kyoto'11 AUROC & "
        f"{owad_pub:.3f} & {owad_rep:.3f} & "
        r"Authors' $\mathrm{lr}{=}10^{-5}$ underfits tabular flows; $\mathrm{lr}{=}10^{-3}$ converges & "
        f"F1 {sum_all.loc['owad','F1_mean']:.3f} $\\to$ \\textbf{{{sum_all.loc['owad_lr3','F1_mean']:.3f}}}\\\\"
    ),
    (
        r"MemStream \cite{bhatia2022memstream} & SYN / NSL / UNSW AUC & "
        f"{ms_syn_pub:.3f}/{ms_nsl_pub:.3f}/{ms_unsw_pub:.3f} & {ms_syn_rep:.3f}/{ms_nsl_rep:.3f}/{ms_unsw_rep:.3f} & "
        r"First-$N$ init bursts; uniform random anchor memory fixes collapse & "
        f"F1 {sum_all.loc['memstream','F1_mean']:.3f} $\\to$ \\textbf{{{sum_all.loc['memstream_rnd','F1_mean']:.3f}}}\\\\"
    ),
    (
        r"Trident$^\S$ \cite{zhao2024trident} & KDD99 4-cls AUC/F1 & "
        r"Code parity$^\S$ & "
        f"{trid_kdd_auc:.3f} / {trid_kdd_f1:.3f} & "
        r"SPOT ($q{=}0.05$) collapses on discrete ties; anchor 1\% FPR / adapt tested & "
        f"F1 {sum_all.loc['trident','F1_mean']:.3f} / {sum_all.loc['trident_t1','F1_mean']:.3f} / {sum_all.loc['trident_adapt','F1_mean']:.3f}\\\\"
    ),
]
write_tab(
    OUT,
    "fidelity_v1.tex",
    "llllll",
    r"Detector & Fidelity benchmark & Published & Reproduced & Streaming protocol gap identified & 7-dataset mean F1 (v0 $\to$ v1)",
    rows_fid,
)

# ==============================================================================
# MAIN TABLE 5: main_rq1_v1.tex (Two-tier budget comparison: Group vs Flow <=200)
# ==============================================================================
GRP_METHODS = [
    "ernp_K5A",
    "kde_ben_grp",
    "gmm_ben_grp",
    "slad_ben_grp",
    "ssf_causal_mm_G",
    "ernp_benonly_K5A",
    "abl_prior_none_K5A",
]
CAP_GRP_METHODS = [
    "ernp_B25_S200_K5A",
]
FLOW_METHODS = [
    "ernp_uncert_K5A",
    "abl_evid_rep_K5A",
    "kde_ben_flow",
    "gmm_ben_flow",
    "knn",
    "slad_ben_flow",
    "slad",
    "ssf_causal",
    "cade_t1",
    "ssf_causal_mm",
    "ae_static",
    "memstream_rnd",
    "gbm_al_uncert",
    "trident",
    "owad_lr3",
    "trident_adapt",
    "iforest",
]

GRP_ALL = GRP_METHODS + CAP_GRP_METHODS
max_per_ds_grp = {ds: max(ds_rows.loc[(ds, m), "F1_mean"] for m in GRP_ALL) for ds in DS7}
max_per_ds_flw = {
    ds: max(
        ds_rows.loc[(ds, m), "F1_mean"]
        for m in FLOW_METHODS
        if not (ds == "ToN_ctx" and m == "trident")
    )
    for ds in DS7
}
max_all_grp = max(sum_all.loc[m, "F1_mean"] for m in GRP_ALL)
max_dev_grp = max(sum_dev.loc[m, "F1_mean"] for m in GRP_ALL)
max_exc_grp = max(sum_exc.loc[m, "F1_mean"] for m in GRP_ALL)
max_all_flw = max(sum_all.loc[m, "F1_mean"] for m in FLOW_METHODS)
max_dev_flw = max(sum_dev.loc[m, "F1_mean"] for m in FLOW_METHODS)
max_exc_flw = max(sum_exc.loc[m, "F1_mean"] for m in FLOW_METHODS)


def build_rq1_block(methods, max_ds, max_all, max_dev, max_exc):
    out = []
    for m in methods:
        cells = []
        for ds in DS7:
            mu = ds_rows.loc[(ds, m), "F1_mean"]
            sd = ds_rows.loc[(ds, m), "F1_sd"]
            s = f"{mu:.3f}$\\pm${sd:.3f}"
            if ds == "ToN_ctx" and m == "trident":
                s = s + r"$^\ddagger$"
            elif np.isclose(mu, max_ds[ds], atol=5e-4):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        m_all = sum_all.loc[m, "F1_mean"]
        m_dev = sum_dev.loc[m, "F1_mean"]
        m_exc = sum_exc.loc[m, "F1_mean"]
        s_all = f"{m_all:.3f}"
        s_dev = f"{m_dev:.3f}"
        s_exc = f"{m_exc:.3f}"
        if np.isclose(m_all, max_all, atol=5e-4):
            s_all = r"\textbf{" + s_all + "}"
        if np.isclose(m_dev, max_dev, atol=5e-4):
            s_dev = r"\textbf{" + s_dev + "}"
        if np.isclose(m_exc, max_exc, atol=5e-4):
            s_exc = r"\textbf{" + s_exc + "}"
        dec_day = la_mean.loc[m, "labels_per_cal_day"] if m in la_mean.index else 0.0
        flw_day = la_mean.loc[m, "unique_flows_per_cal_day"] if m in la_mean.index else 0.0
        s_lbl = f"{dec_day:.0f} / {flw_day:.0f}"
        out.append(MNAME[m] + " & " + " & ".join(cells) + f" & {s_all} & {s_dev} & {s_exc} & {s_lbl}\\\\")
    return out


rows_rq1 = [
    r"\multicolumn{12}{@{}l}{\textit{Panel A: Group-decision budget ($\le 200$ analyst group decisions/day; label propagated to cluster members)}}\\"
]
rows_rq1 += build_rq1_block(GRP_METHODS, max_per_ds_grp, max_all_grp, max_dev_grp, max_exc_grp)
rows_rq1.append(
    r"\multicolumn{12}{@{}l}{\textit{\quad Group propagation capped at $\le 200$ training flows/day ($\le 25$ group decisions/day; propagated flows included in cap)}}\\"
)
rows_rq1 += build_rq1_block(CAP_GRP_METHODS, max_per_ds_grp, max_all_grp, max_dev_grp, max_exc_grp)
rows_rq1.append(r"\midrule")
rows_rq1.append(
    r"\multicolumn{12}{@{}l}{\textit{Panel B: Strict per-flow or label-free budget ($\le 200$ labeled flows/day; zero cluster propagation)}}\\"
)
rows_rq1 += build_rq1_block(FLOW_METHODS, max_per_ds_flw, max_all_flw, max_dev_flw, max_exc_flw)

write_tab(
    OUT,
    "main_rq1_v1.tex",
    "lccccccccccc",
    r"Method & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & All 7 & Dev 3 & Excl.\ 4 & Dec./Flows/d",
    rows_rq1,
)

# ==============================================================================
# MAIN TABLE 6: rq1_summary_v1.tex (Multi-metric, family-macro ZD, stats)
# ==============================================================================
sim_all_f1 = real_df[real_df["dataset"] == "SIMARGL_all"].set_index("method")["F1_mean"]

GRP_SUM = [
    "ernp_K5A",
    "kde_ben_grp",
    "gmm_ben_grp",
    "slad_ben_grp",
]
FLOW_SUM = [
    "ernp_uncert_K5A",
    "abl_evid_rep_K5A",
    "kde_ben_flow",
    "gmm_ben_flow",
    "knn",
    "slad_ben_flow",
    "ssf_causal",
    "cade_t1",
    "memstream_rnd",
    "trident",
    "owad_lr3",
    "ssf_causal_mm",
    "slad",
    "ae_static",
    "gbm_al_uncert",
    "iforest",
    "trident_adapt",
]

st_grp = stat_df[
    (stat_df["comparison_family"] == "headline_9comp_ssf_mm")
    & (stat_df["ours"] == "ernp_K5A")
    & (stat_df["metric"] == "F1")
    & (stat_df["block_scheme"] == "7_datasets")
].set_index("baseline")
st_flw = stat_df[
    (stat_df["comparison_family"] == "matched_flow_le200_9comp_strongest")
    & (stat_df["ours"] == "ernp_uncert_K5A")
    & (stat_df["metric"] == "F1")
    & (stat_df["block_scheme"] == "7_datasets")
].set_index("baseline")

rows_sum = [
    r"\multicolumn{11}{@{}l}{\textit{Panel A: Group-decision methods (Wins and $p_2$ vs.\ ERNP, $B{=}200$ groups; 10-method Friedman $p=5.2\times 10^{-4}$)}}\\"
]
for panel_tag, mlist in [("GRP", GRP_SUM), ("FLW", FLOW_SUM)]:
    if panel_tag == "FLW":
        rows_sum.append(r"\midrule")
        rows_sum.append(
            r"\multicolumn{11}{@{}l}{\textit{Panel B: Strict $\le 200$ labeled flows/day or zero-label methods (Wins and $p_2$ vs.\ ERNP, uncertainty; 10-method Friedman $p=5.0\times 10^{-4}$)}}\\"
        )
    for m in mlist:
        z = sum_all.loc[m]
        if m in sim_all_f1.index:
            pub7 = (7.0 * z["F1_mean"] - ds_rows.loc[("SIMARGL", m), "F1_mean"] + sim_all_f1.loc[m]) / 7.0
            s_pub = f"{pub7:.3f}"
        else:
            s_pub = "--"
        if panel_tag == "GRP":
            if m == "ernp_K5A":
                s_p = r"ref.\ (Grp)"
            elif m in st_grp.index:
                r_st = st_grp.loc[m]
                s_p = f"{int(r_st['wins'])}/7 ({r_st['p_two_sided']:.3f})"
            else:
                wins = sum(ds_rows.loc[(d, "ernp_K5A"), "F1_mean"] > ds_rows.loc[(d, m), "F1_mean"] for d in DS7)
                s_p = f"{wins}/7"
        else:
            if m == "ernp_uncert_K5A":
                s_p = r"ref.\ (Flow)"
            elif m in st_flw.index:
                r_st = st_flw.loc[m]
                s_p = f"{int(r_st['wins'])}/7 ({r_st['p_two_sided']:.3f})"
            else:
                wins = sum(ds_rows.loc[(d, "ernp_uncert_K5A"), "F1_mean"] > ds_rows.loc[(d, m), "F1_mean"] for d in DS7)
                s_p = rf"{wins}/7$^\S$"
        rows_sum.append(
            f"{MNAME[m]} & {z['F1_mean']:.3f} & {z['MCC_mean']:.3f} & {z['AUROC_mean']:.3f} & {100*z['FPR_mean']:.2f} & "
            f"{z['macro_zero_day_recall_mean']:.3f} & {z['macro_zd_first_period_recall_mean']:.3f} & "
            f"{z['macro_zd_recall_at1fpr_mean']:.3f} & {z['macro_zd_first_period_at1fpr_mean']:.3f} & "
            f"{s_pub} & {s_p}\\\\"
        )

write_tab(
    OUT,
    "rq1_summary_v1.tex",
    "lcccccccccc",
    r" & \multicolumn{4}{c}{Operating rule (7-dataset mean)} & \multicolumn{2}{c}{Fam.-macro unseen (own)} & \multicolumn{2}{c}{Fam.-macro unseen ($\le 1\%$ ceil.)} & & \\"
    "\n"
    r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
    "\n"
    r"Method & F1 & MCC & AUROC & FPR\% & Stream & 1st per. & Stream & 1st per. & Pub.-7 F1 & Wins ($p_2$)",
    rows_sum,
)

# ==============================================================================
# MAIN TABLE 7: poison_camo_v1.tex (RQ2 protocol-valid + probabilistic analyst + camo)
# ==============================================================================
prob_agg = prob_df.groupby(["dataset", "method"])[["payload_recall", "FPR"]].mean()
pois_agg = pois_df.set_index(["dataset", "method"])


def get_pr(ds, m):
    if (ds, m) in prob_agg.index:
        return f"{prob_agg.loc[(ds, m), 'payload_recall']:.3f}"
    if (ds, m) in pois_agg.index:
        return f"{pois_agg.loc[(ds, m), 'payload_recall_mean']:.3f}"
    return "--"


POIS_ROWS = [
    ("abl_self_K5A", r"ERNP fed its own verdicts (self-update)", False),
    ("ernp_B0_K5A", r"ERNP, no online labels ($B{=}0$)", False),
    ("ernp_K5A", r"\textbf{ERNP} ($B{=}200$ groups)", True),
    ("ernp_uncert_K5A", r"\textbf{ERNP, uncertainty} ($\le 200$ flows)", True),
    ("abl_evid_rep_K5A", r"\textbf{ERNP, rep.-only} ($\le 200$ flows)", True),
    ("abl_retr_none_K5A", r"ERNP, no retraction", True),
    ("ssf_causal_mm", r"SSF (MinMax, 200 flows)", True),
    ("ssf_causal", r"SSF ($z$-score, 200 flows)", "R_ONLY"),
    ("kde_ben_grp", r"KDE-Ben-Grp", True),
    ("gmm_ben_grp", r"GMM-Ben-Grp", True),
    ("slad_ben_grp", r"SLAD-Ben-Grp", True),
    ("memstream_rnd", r"MemStream (rand.\ mem.)", False),
    ("owad_lr3", r"OWAD ($\mathrm{lr}{=}10^{-3}$)", False),
]

rows_pois = []
for base_m, label, mode in POIS_ROWS:
    cells = []
    for ds in ("CIDDS_ctx_injvalidinit_bf", "CIDDS_ctx_injvalidresp_bf"):
        r0 = get_pr(ds, base_m)
        if mode is True:
            plin = get_pr(ds, base_m + "_PLin")
            plog = get_pr(ds, base_m + "_PLog")
            r50 = get_pr(ds, base_m + "_R50")
            r100 = get_pr(ds, base_m + "_R100")
        elif mode == "PLIN_ONLY":
            plin = get_pr(ds, base_m + "_PLin")
            plog = get_pr(ds, base_m + "_PLog")
            r50, r100 = "--", "--"
        elif mode == "R_ONLY":
            plin, plog = "--", "--"
            r50 = get_pr(ds, base_m + "_R50")
            r100 = get_pr(ds, base_m + "_R100")
        else:
            plin = plog = r50 = r100 = "--"
        cells.extend([r0, plin, plog, r50, r100])
    # Camouflage columns on feature-space initiator: 0, 1, 3 decoys
    c0 = get_pr("CIDDS_ctx_injinit_bf", base_m)
    c1 = get_pr("CIDDS_ctx_injcamo1_bf", base_m)
    c3 = get_pr("CIDDS_ctx_injcamo3_bf", base_m)
    cells.extend([c0, c1, c3])
    rows_pois.append(label + " & " + " & ".join(cells) + r"\\")

write_tab(
    OUT,
    "poison_camo_v1.tex",
    "l" + "ccccc" * 2 + "ccc",
    r" & \multicolumn{5}{c}{Protocol-valid initiator (payload recall)} & \multicolumn{5}{c}{Protocol-valid responder (payload recall)} & \multicolumn{3}{c}{Camouflage decoys}\\"
    "\n"
    r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-14}"
    "\n"
    r"Method & R0 & PLin & PLog & R50 & R100 & R0 & PLin & PLog & R50 & R100 & 0 & 1 & 3",
    rows_pois,
)

# ==============================================================================
# MAIN TABLE 8: groups_effort_v1.tex (RQ3 7-dataset group purity & label accounting)
# ==============================================================================
la_ernp = la_df[(la_df["method"] == "ernp_K5A") & (la_df["dataset"].isin(DS7))].set_index("dataset")
rows_grp = []
for ds in DS7:
    g = gp_df[gp_df["dataset"] == ds].mean(numeric_only=True)
    l = la_ernp.loc[ds]
    rows_grp.append(
        f"{DSN_LONG[ds]} & {g['active_decision_days']:.1f}/{g['calendar_dates']:.0f} & "
        f"{g['decisions_per_active_day']:.1f} & {g['decisions_per_calendar_date']:.1f} & "
        f"{l['unique_flows_per_cal_day']:,.0f} & {g['group_size_median']:.0f} ({g['group_size_p90']:.0f}) & "
        f"{g['singleton_benign_group_pct']:.1f} & {g['impure_benign_group_pct']:.2f} & "
        f"{g['benign_group_attack_flow_pct']:.2f} & {g['attack_group_benign_flow_pct']:.2f}\\\\"
    )
write_tab(
    OUT,
    "groups_effort_v1.tex",
    "lccccccccc",
    r"Dataset & Dec.\ d/UTC d & Dec./act.\ d & Dec./UTC d & Training flows/d & Size med.\ (p90) & Singleton \% & Impure ben.\ \% & Att.\ in ben.\ \% & Ben.\ in att.\ \%",
    rows_grp,
)

# ==============================================================================
# MAIN TABLE 9: ablation_mech_v1.tex (Panel A: ablations; Panel B: 4-region distance)
# ==============================================================================
# Panel A: ablation_tests_two_sided.csv + per-dataset deltas
abl_f1 = abl_test_df[abl_test_df["metric"] == "F1"].set_index("ablation")
abl_mcc = abl_test_df[abl_test_df["metric"] == "MCC"].set_index("ablation")

# Get per-dataset F1 for ablations from hyperparameter_sensitivity_6params.csv and rapid_drift_and_mechanism_checks.csv
sens_piv = sens_df.set_index(["dataset", "method"])["F1_mean"]
rapid_piv = rapid_df.set_index(["dataset", "method"])["F1_mean"]


def get_abl_f1(ds, m):
    if (ds, m) in sens_piv.index:
        return sens_piv.loc[(ds, m)]
    if (ds, m) in rapid_piv.index:
        return rapid_piv.loc[(ds, m)]
    if (ds, m) in ds_rows.index:
        return ds_rows.loc[(ds, m), "F1_mean"]
    raise KeyError(f"Missing F1 for {(ds, m)}")


ABL_ITEMS = [
    ("abl_prior_none_K5A", r"No novelty prior (GBM+AL-Group)"),
    ("abl_feat_flow_K5A", r"No temporal-context features (flow-only)"),
    ("ernp_B0_K5A", r"No online analyst labels ($B{=}0$)"),
    ("abl_prior_uniform_K5A", r"Uniform box novelty prior"),
    ("abl_prior_scarf_K5A", r"Per-feature independent-donor prior (SCARF)"),
    ("abl_prior_marginal_K5A", r"Empirical marginal product prior"),
    ("abl_evid_rep_K5A", r"Representative-only labels ($\le 200$ flows)"),
    ("ernp_analytic_K5A", r"Analytic inference retraction (3-class $K{=}1$ GBDT)"),
    ("ernp_noexact_K5A", r"Retraction excluding $d{=}0$ exact matches"),
    ("abl_retr_none_K5A", r"No retraction ($r_t\equiv 1$)"),
    ("ernp_K5", r"FIFO attack window (unanchored)"),
]

import sys as _sys
_sys.path.insert(0, str(ROOT / "exp"))
from inference import signed_rank as _signed_rank, holm as _holm

abl_rows_calc = []
for m, label in ABL_ITEMS:
    deltas = [get_abl_f1(ds, m) - get_abl_f1(ds, "ernp_K5A") for ds in DS7]
    worse_unr = sum(d < 0 for d in deltas)
    if m in abl_mcc.index:
        d_mcc = float(abl_mcc.loc[m, "mean_delta_vs_ERNP"])
    else:
        mcc_e = [rapid_df.set_index(["dataset", "method"]).loc[(ds, "ernp_K5A"), "MCC_mean"] for ds in DS7]
        mcc_m = [rapid_df.set_index(["dataset", "method"]).loc[(ds, m), "MCC_mean"] for ds in DS7]
        d_mcc = float(np.mean(np.array(mcc_m) - np.array(mcc_e)))
    p2 = float(_signed_rank(np.array(deltas), "two-sided"))
    abl_rows_calc.append((m, label, deltas, d_mcc, worse_unr, p2))

abl_holm_11 = _holm([x[5] for x in abl_rows_calc])

rows_abl = [
    r"\textbf{ERNP} (reference F1) & "
    + " & ".join(f"{get_abl_f1(ds, 'ernp_K5A'):.3f}" for ds in DS7)
    + f" & {np.mean([get_abl_f1(ds, 'ernp_K5A') for ds in DS7]):.3f} & -- & -- & --\\\\",
    r"\midrule",
]
for (m, label, deltas, d_mcc, worse_unr, p2), ph in zip(abl_rows_calc, abl_holm_11):
    p_str = f"{p2:.3f} ({ph:.3f})"
    d_cells = [f"{v:+.3f}" for v in deltas]
    rows_abl.append(
        f"{label} & "
        + " & ".join(d_cells)
        + f" & {np.mean(deltas):+.3f} & {d_mcc:+.3f} & {worse_unr}/7 & {p_str}\\\\"
    )

write_tab(
    OUT,
    "ablation_v1.tex",
    "lccccccccccc",
    r"Variant ($\varDelta$F1 vs.\ ERNP) & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & Mean $\varDelta$F1 & Mean $\varDelta$MCC & Worse & $p_2$ (Holm)",
    rows_abl,
)

# Panel B of Table 9: Pre-period distance audit using reconstructed groups
reg_ben = retr_reg_df[retr_reg_df["traffic_class"] == "benign"].set_index(["dataset", "region"])
reg_zd = retr_reg_df[retr_reg_df["traffic_class"] == "zero_day_attack"].set_index(["dataset", "region"])
rb200 = retr_b_df.set_index(["dataset", "method"])

REGIONS = ["d_eq_0_exact_dup", "0_lt_d_le_eps_nondup_neigh", "eps_lt_d_le_3eps_tail", "d_gt_3eps_outside"]
rows_reg = []
for ds in DS7:
    cells = []
    for rg in REGIONS:
        b_e = 100.0 * reg_ben.loc[(ds, rg), "alert_rate_ernp_mean"]
        b_n = 100.0 * reg_ben.loc[(ds, rg), "alert_rate_no_retr_mean"]
        sh = reg_ben.loc[(ds, rg), "share_of_class_pct_mean"]
        if sh < 0.05 or np.isnan(b_e):
            cells.append("--")
        else:
            cells.append(f"{b_n:.2f}$\\to${b_e:.2f}")
    # Daily benign alert counts without and with retraction
    al_e200 = rb200.loc[(ds, "ernp_K5A"), "benign_alerts_per_day_mean"]
    al_n200 = rb200.loc[(ds, "abl_retr_none_K5A"), "benign_alerts_per_day_mean"]
    al_e25 = rb200.loc[(ds, "ernp_B25_K5A"), "benign_alerts_per_day_mean"]
    al_n25 = rb200.loc[(ds, "abl_retr_none_B25_K5A"), "benign_alerts_per_day_mean"]
    shift_far_benign = reg_ben.loc[(ds, "d_gt_3eps_outside"), "mean_fitted_score_shift_mean"]
    shift_far_unseen = reg_zd.loc[(ds, "d_gt_3eps_outside"), "mean_fitted_score_shift_mean"]
    zd_far_e = reg_zd.loc[(ds, "d_gt_3eps_outside"), "alert_rate_ernp_mean"]
    zd_far_n = reg_zd.loc[(ds, "d_gt_3eps_outside"), "alert_rate_no_retr_mean"]
    rows_reg.append(
        f"{DSN[ds]} & " + " & ".join(cells) +
        f" & {al_n200:,.0f}$\\to${al_e200:,.0f} & {al_n25:,.0f}$\\to${al_e25:,.0f} & "
        f"{shift_far_benign:+.2f} & {shift_far_unseen:+.2f} & {zd_far_n:.3f}$\\to${zd_far_e:.3f}\\\\"
    )

write_tab(
    OUT,
    "retraction_regions_v1.tex",
    "lccccccccc",
    r" & \multicolumn{4}{c}{Benign FPR \% by pre-period distance (fixed-alert no retr.\ $\to$ ERNP)} & \multicolumn{2}{c}{Autonomous benign alerts/day (no retr.\ $\to$ ERNP)} & \multicolumn{3}{c}{Far region ($>3\epsilon$, fixed-alert replay)}\\"
    "\n"
    r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}"
    "\n"
    r"Dataset & $d\le 10^{-6}$ & $(10^{-6},\epsilon]$ & $(\epsilon,3\epsilon]$ & $>3\epsilon$ & $B{=}200$ & $B{=}25$ & Mean $\varDelta s$ (benign) & Mean $\varDelta s$ (unseen) & Unseen recall",
    rows_reg,
)

# ==============================================================================
# MAIN TABLE 10: cost_realism_v1.tex (Runtime, memory, rapid drift, realism)
# ==============================================================================
b_agg = bench_df.groupby("method").agg(
    init_min=("init_train_s", "min"),
    init_max=("init_train_s", "max"),
    upd_mean=("mean_period_update_s", "mean"),
    us_mean=("score_us_per_flow", "mean"),
    ram_max=("peak_ram_mb", "max"),
    vram_max=("peak_gpu_vram_mb", "max"),
    et_max=("et_array_mb", "max"),
    et_mean=("et_array_mb", "mean"),
)

BENCH_METHODS = [
    ("ernp_K5A", r"\textbf{ERNP} ($K{=}5$, 4 CPU thr.)"),
    ("ernp_uncert_K5A", r"\textbf{ERNP, uncertainty} (4 CPU thr.)"),
    ("abl_evid_rep_K5A", r"\textbf{ERNP, rep.-only} (4 CPU thr.)"),
    ("kde_ben_grp", r"KDE-Ben-Grp (GPU kernel eval.)"),
    ("gmm_ben_grp", r"GMM-Ben-Grp (4 CPU thr.)"),
    ("slad_ben_grp", r"SLAD-Ben-Grp (CUDA GPU)"),
    ("ssf_causal_mm", r"SSF (MinMax, CUDA GPU)"),
    ("cade_t1", r"CADE ($\tau$ at 1\%, CUDA GPU)"),
    ("owad_lr3", r"OWAD ($\mathrm{lr}{=}10^{-3}$, CUDA GPU)"),
    ("memstream_rnd", r"MemStream (rand., CUDA GPU)"),
    ("trident_t1", r"Trident (per-class AE, CUDA GPU)"),
    ("knn", r"$k$NN (4 CPU thr.)"),
]
rows_cost = []
for m, lab in BENCH_METHODS:
    if m not in b_agg.index:
        continue
    r = b_agg.loc[m]
    vram_s = f"{r['vram_max']:.0f}" if r["vram_max"] > 1.0 else "0 (CPU)"
    et_s = f"{r['et_mean']:.2f} (max {r['et_max']:.2f})" if r["et_max"] > 0 else "--"
    init_s = f"{r['init_min']:.1f}" if f"{r['init_min']:.1f}" == f"{r['init_max']:.1f}" else f"{r['init_min']:.1f}--{r['init_max']:.1f}"
    rows_cost.append(
        f"{lab} & {init_s} & {r['upd_mean']:.2f} & "
        f"{r['us_mean']:.1f} & {r['ram_max']:.0f} & {vram_s} & {et_s}\\\\"
    )

write_tab(
    OUT,
    "cost_v1.tex",
    "lcccccc",
    r"Method (hardware) & Init.\ fit (s) & Update/per.\ (s) & Score ($\mu$s/flow) & Peak RAM (MB) & Peak VRAM (MB) & $\mathcal{E}_t$ array (MB)",
    rows_cost,
)

# Panel B of Table 10: Realism, CTU-13 Verified Normal, and ToN rapid-drift surge checks
real_piv = real_df.set_index(["dataset", "method"])
rap_piv = rapid_df.set_index(["dataset", "method"])

rows_real = [
    (
        r"CIC-IDS2017: standard complete-flow replay & "
        f"{real_piv.loc[('CIC17','ernp_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17','ernp_uncert_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17','ssf_causal_mm'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17','kde_ben_grp'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17','cade_t1'),'F1_mean']:.3f}\\\\"
    ),
    (
        r"CIC-IDS2017: completed-only temporal context & "
        f"{real_piv.loc[('CIC17_compctx','ernp_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_compctx','ernp_uncert_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_compctx','ssf_causal_mm'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_compctx','kde_ben_grp'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_compctx','cade_t1'),'F1_mean']:.3f}\\\\"
    ),
    (
        r"CIC-IDS2017: uniform sampling (no rare-family floor) & "
        f"{real_piv.loc[('CIC17_unif','ernp_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_unif','ernp_uncert_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_unif','ssf_causal_mm'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_unif','kde_ben_grp'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('CIC17_unif','cade_t1'),'F1_mean']:.3f}\\\\"
    ),
    (
        r"CTU-13: verified Normal only vs.\ botnet (excl.\ background) & "
        f"{ctu_df.loc['ernp_K5A','F1_verified_normal_vs_botnet_mean']:.3f} & "
        f"{ctu_df.loc['ernp_uncert_K5A','F1_verified_normal_vs_botnet_mean']:.3f} & "
        f"{ctu_df.loc['ssf_causal_mm','F1_verified_normal_vs_botnet_mean']:.3f} & "
        f"{ctu_df.loc['kde_ben_grp','F1_verified_normal_vs_botnet_mean']:.3f} & "
        f"{ctu_df.loc['cade_t1','F1_verified_normal_vs_botnet_mean']:.3f}\\\\"
    ),
    (
        r"SIMARGL2021: unfiltered published labels & "
        f"{real_piv.loc[('SIMARGL_all','ernp_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('SIMARGL_all','ernp_uncert_K5A'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('SIMARGL_all','ssf_causal_mm'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('SIMARGL_all','kde_ben_grp'),'F1_mean']:.3f} & "
        f"{real_piv.loc[('SIMARGL_all','cade_t1'),'F1_mean']:.3f}\\\\"
    ),
    r"\midrule",
    r"\multicolumn{6}{@{}l}{\textit{Rapid-drift mitigation on NF-ToN-IoT-v3 (group ERNP, same daily budget cap $B{=}200$):}} \\",
    (
        r"\quad Surge-triggered 6\,h micro-update ($>3\times$ target rate) & "
        r"\multicolumn{5}{l}{"
        f"ToN F1: {rap_piv.loc[('ToN_ctx','ernp_K5A'),'F1_mean']:.3f}$\\to$\\textbf{{{rap_piv.loc[('ToN_ctx','ernp_surge_K5A'),'F1_mean']:.3f}}};\\quad "
        f"MCC: {rap_piv.loc[('ToN_ctx','ernp_K5A'),'MCC_mean']:.3f}$\\to$\\textbf{{{rap_piv.loc[('ToN_ctx','ernp_surge_K5A'),'MCC_mean']:.3f}}};\\quad "
        f"FPR: {100*rap_piv.loc[('ToN_ctx','ernp_K5A'),'FPR_mean']:.1f}\\%$\\to${100*rap_piv.loc[('ToN_ctx','ernp_surge_K5A'),'FPR_mean']:.1f}\\%\\quad "
        f"(4\\,h cadence F1: {rap_piv.loc[('ToN_ctx','ernp_P4_K5A'),'F1_mean']:.3f};\\ 7-stream surge F1: \\textbf{{{np.mean([rap_piv.loc[(d,'ernp_surge_K5A'),'F1_mean'] for d in DS7]):.3f}}})"
        r"}\\"
    ),
]
write_tab(
    OUT,
    "realism_v1.tex",
    "lccccc",
    r"Audit / operating condition & ERNP & ERNP (uncert.) & SSF (MinMax) & KDE-Ben & CADE (1\% FPR)",
    rows_real,
)

# ==============================================================================
# SUPPLEMENTARY TABLES (S1 - S14) -> IEEE_ACCESS_v1/supp_tables/ + supplementary_v1.tex
# ==============================================================================
# S2: Before vs After baselines across all 7 datasets
BBA_METHODS = [
    "ernp_K5A", "ernp_uncert_K5A", "abl_evid_rep_K5A",
    "ssf_causal", "ssf_causal_mm",
    "cade", "cade_t1",
    "owad", "owad_lr3",
    "memstream", "memstream_rnd",
    "trident", "trident_t1", "trident_adapt",
    "kde_ben_grp", "kde_ben_flow", "gmm_ben_grp", "gmm_ben_flow",
    "slad", "slad_ben_grp", "slad_ben_flow", "gbm_al_uncert", "knn", "ae_static", "iforest",
]
NATIVE_WIN_SSF_METHODS = ["ssf_causal_mm_W20000_Bday", "ssf_causal_mm_W20000", "ssf_causal_W20000"]
rows_s2 = []
for m in BBA_METHODS:
    if m not in sum_all.index:
        continue
    cells = [f"{ds_rows.loc[(d, m), 'F1_mean']:.3f}" for d in DS7]
    rows_s2.append(
        f"{MNAME.get(m, m)} & " + " & ".join(cells) +
        f" & {sum_all.loc[m, 'F1_mean']:.3f} & {sum_all.loc[m, 'MCC_mean']:.3f} & {sum_all.loc[m, 'AUROC_mean']:.3f}\\\\"
    )
rows_s2.append(r"\midrule")
rows_s2.append(
    r"\multicolumn{11}{@{}l}{\textit{Outside hard per-UTC-day $\le 200$ cap (native $W{=}20$k window: stream-average 200/active UTC day and uncapped):}}\\"
)
for m in NATIVE_WIN_SSF_METHODS:
    if m not in sum_all.index:
        continue
    cells = [f"{ds_rows.loc[(d, m), 'F1_mean']:.3f}" if (d, m) in ds_rows.index else "--" for d in DS7]
    rows_s2.append(
        f"{MNAME.get(m, m)} & " + " & ".join(cells) +
        f" & {sum_all.loc[m, 'F1_mean']:.3f} & {sum_all.loc[m, 'MCC_mean']:.3f} & {sum_all.loc[m, 'AUROC_mean']:.3f}\\\\"
    )
write_tab(
    SUPP, "s2_before_after.tex", "lcccccccccc",
    r"Method & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & Mean F1 & Mean MCC & Mean AUROC",
    rows_s2,
)

# S3: (a) Operating vs Retrospective nominal <=1% FPR ceiling precision, recall, realized FPR, and whole-stream / first-period unseen recall
#     (7-dataset mean +- SD across the 5 seeds), and (b) Per-dataset 5-seed mean +- SD of first-period unseen recall
op_piv = op_df[op_df["dataset"].isin(DS7)].groupby("method").mean(numeric_only=True)
zd_sd_piv = dev_df[dev_df["dataset"].isin(DS7)].groupby("method").mean(numeric_only=True)
runs_7_by_seed = (
    runs_df[runs_df["dataset"].isin(DS7)]
    .groupby(["method", "seed"])[
        ["macro_zero_day_recall", "macro_zd_first_period_recall", "macro_zd_recall_at1fpr", "macro_zd_first_period_at1fpr"]
    ]
    .mean()
)
zd_across_seed_sd = runs_7_by_seed.groupby("method").std(ddof=1)
rows_s3 = []
for m in BBA_METHODS + ["ssf_causal_mm_W20000_Bday"]:
    if m not in op_piv.index or m not in zd_sd_piv.index or m not in zd_across_seed_sd.index:
        continue
    r = op_piv.loc[m]
    z = zd_sd_piv.loc[m]
    zs = zd_across_seed_sd.loc[m]
    rows_s3.append(
        f"{MNAME.get(m, m)} & {100*r['online_FPR_mean']:.2f} & {100*z['first_period_benign_fpr_mean']:.2f} & {r['online_precision_mean']:.3f} & "
        f"{r['online_recall_mean']:.3f} & {r['online_F1_mean']:.3f} & "
        f"{z['macro_zero_day_recall_mean']:.3f}$\\pm${zs['macro_zero_day_recall']:.3f} & "
        f"{z['macro_zd_first_period_recall_mean']:.3f}$\\pm${zs['macro_zd_first_period_recall']:.3f} & "
        f"{100*r['realized_fpr_at1fpr_mean']:.2f} & {r['retro_1fpr_precision_mean']:.3f} & {r['retro_1fpr_recall_mean']:.3f} & "
        f"{z['macro_zd_recall_at1fpr_mean']:.3f}$\\pm${zs['macro_zd_recall_at1fpr']:.3f} & "
        f"{z['macro_zd_first_period_at1fpr_mean']:.3f}$\\pm${zs['macro_zd_first_period_at1fpr']:.3f}\\\\"
    )
write_tab(
    SUPP, "s3_op_vs_retro1fpr.tex", "lcccccccccccc",
    r" & \multicolumn{7}{c}{Online anchor-holdout operating point ($\tau$)} & \multicolumn{5}{c}{Retrospective nominal $\le 1\%$ stream-benign FPR ceiling ($\tau_{1\%}$)}\\"
    "\n" + r"\cmidrule(lr){2-8}\cmidrule(lr){9-13}" + "\n"
    r"Method & FPR\% & 1st-p.\ FPR\% & Prec. & Recall & F1 & Stream unseen & 1st-per.\ unseen & Real.\ FPR\% & Prec. & Rec. & Stream unseen & 1st-per.\ unseen",
    rows_s3,
)

rows_s3b = []
for m in BBA_METHODS + ["ssf_causal_mm_W20000_Bday"]:
    if m not in zd_sd_piv.index:
        continue
    cells = [
        f"{ds_rows.loc[(d, m), 'macro_zd_first_period_recall_mean']:.3f}$\\pm${ds_rows.loc[(d, m), 'macro_zd_first_period_recall_sd']:.3f}"
        for d in DS7
    ]
    z = zd_sd_piv.loc[m]
    rows_s3b.append(
        f"{MNAME.get(m, m)} & "
        + " & ".join(cells)
        + f" & {z['macro_zd_first_period_recall_mean']:.3f} & {z['macro_zd_first_period_at1fpr_mean']:.3f}\\\\"
    )
write_tab(
    SUPP, "s3b_first_period_per_dataset.tex", "lccccccccc",
    r"Method & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & Mean ($\tau$) & Mean ($\tau_{1\%}$)",
    rows_s3b,
)

# S4: Two-sided statistical tests (n=7 and n=6 CIC-merged) & paired effect sizes for whole-stream F1 and first-period unseen recall
eff_piv = eff_df.set_index(["ours", "baseline", "metric"])
rows_s4 = []
for fam, ours_m, met, fam_lab in [
    ("headline_9comp_ssf_mm", "ernp_K5A", "F1", "Whole-stream F1 --- Group budget (vs.\\ ERNP)"),
    ("matched_flow_le200_9comp_strongest", "ernp_uncert_K5A", "F1", "Whole-stream F1 --- Matched Flow $\\le 200$/day (vs.\\ ERNP, uncertainty)"),
    ("headline_9comp_ssf_mm", "ernp_K5A", "macro_zd_first_period_recall", "First-period unseen recall at $\\tau$ --- Group budget (vs.\\ ERNP)"),
    ("matched_flow_le200_9comp_strongest", "ernp_uncert_K5A", "macro_zd_first_period_recall", "First-period unseen recall at $\\tau$ --- Matched Flow $\\le 200$/day (vs.\\ ERNP, uncertainty)"),
    ("headline_9comp_ssf_mm", "ernp_K5A", "macro_zd_first_period_at1fpr", "First-period unseen recall at $\\tau_{1\\%}$ --- Group budget (vs.\\ ERNP)"),
    ("matched_flow_le200_9comp_strongest", "ernp_uncert_K5A", "macro_zd_first_period_at1fpr", "First-period unseen recall at $\\tau_{1\\%}$ --- Matched Flow $\\le 200$/day (vs.\\ ERNP, uncertainty)"),
]:
    sub7 = stat_df[(stat_df["comparison_family"] == fam) & (stat_df["ours"] == ours_m) & (stat_df["metric"] == met) & (stat_df["block_scheme"] == "7_datasets")].set_index("baseline")
    sub6 = stat_df[(stat_df["comparison_family"] == fam) & (stat_df["ours"] == ours_m) & (stat_df["metric"] == met) & (stat_df["block_scheme"] == "6_testbed_blocks_CIC17_18_merged")].set_index("baseline")
    fp7 = sub7["friedman_p"].iloc[0]
    cd7 = sub7["nemenyi_CD"].iloc[0]
    rk7 = sub7["ours_friedman_rank"].iloc[0]
    rows_s4.append(
        rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{fam_lab}: Friedman $p={fp7:.6f}$, Nemenyi $\mathrm{{CD}}={cd7:.2f}$, ours mean rank $={rk7:.2f}$}}}}\\"
    )
    for b in sub7.index:
        r7 = sub7.loc[b]
        r6 = sub6.loc[b]
        ef = eff_piv.loc[(ours_m, b, met)]
        rows_s4.append(
            f"{MNAME.get(b, b)} & {ef['mean_diff']:+.3f} [{ef['ci95_lo']:+.3f}, {ef['ci95_hi']:+.3f}] & "
            f"{int(r7['wins'])}/7 & {r7['baseline_friedman_rank']:.2f} & {r7['p_two_sided']:.4f} & {r7['p_two_sided_holm']:.4f} & "
            f"{int(r6['wins'])}/6 & {r6['p_two_sided']:.4f} & {r6['p_two_sided_holm']:.4f}\\\\"
        )
    if fam == "matched_flow_le200_9comp_strongest" and met == "F1":
        sub7_ad = stat_df[(stat_df["comparison_family"] == "matched_flow_le200_9comp") & (stat_df["ours"] == ours_m) & (stat_df["metric"] == "F1") & (stat_df["block_scheme"] == "7_datasets")].set_index("baseline")
        sub6_ad = stat_df[(stat_df["comparison_family"] == "matched_flow_le200_9comp") & (stat_df["ours"] == ours_m) & (stat_df["metric"] == "F1") & (stat_df["block_scheme"] == "6_testbed_blocks_CIC17_18_merged")].set_index("baseline")
        sub7_ad_mcc = stat_df[(stat_df["comparison_family"] == "matched_flow_le200_9comp") & (stat_df["ours"] == ours_m) & (stat_df["metric"] == "MCC") & (stat_df["block_scheme"] == "7_datasets")].set_index("baseline")
        r7_ad = sub7_ad.loc["trident_adapt"]
        r6_ad = sub6_ad.loc["trident_adapt"]
        ef_ad = eff_piv.loc[(ours_m, "trident_adapt", "F1")]
        rows_s4.append(
            rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{\quad Sensitivity substituting online Trident-Adapt (200 flows/d) for static Trident: F1 Friedman $p={r7_ad['friedman_p']:.6f}$ (rank ${r7_ad['ours_friedman_rank']:.2f}$); MCC Friedman $p={sub7_ad_mcc['friedman_p'].iloc[0]:.6f}$}}}}\\"
        )
        rows_s4.append(
            f"\\quad {MNAME['trident_adapt']} & {ef_ad['mean_diff']:+.3f} [{ef_ad['ci95_lo']:+.3f}, {ef_ad['ci95_hi']:+.3f}] & "
            f"{int(r7_ad['wins'])}/7 & {r7_ad['baseline_friedman_rank']:.2f} & {r7_ad['p_two_sided']:.4f} & {r7_ad['p_two_sided_holm']:.4f} & "
            f"{int(r6_ad['wins'])}/6 & {r6_ad['p_two_sided']:.4f} & {r6_ad['p_two_sided_holm']:.4f}\\\\"
        )
    rows_s4.append(r"\midrule")
rows_s4.pop()
write_tab(
    SUPP, "s4_stats_twosided.tex", "lcccccccc",
    r"Comparator & $\varDelta$ [95\% CI] & Wins ($n{=}7$) & Rank & $p_2$ ($n{=}7$) & Holm ($n{=}7$) & Wins ($n{=}6$) & $p_2$ ($n{=}6$) & Holm ($n{=}6$)",
    rows_s4,
)

# S5: Complete 7-field + peak single-UTC-day label accounting summary (7-dataset means)
TIER_DISPLAY = {
    "alert_group_decisions_le_200_per_day": r"Group ($\le 200$ groups/d)",
    "matched_per_flow_le_200_per_day": r"Flow ($\le 200$ flows/UTC d)",
    "zero_online_labels": r"None (0 online labels)",
    "native_window_prorata_200_per_active_utc_day": r"Window avg.\ (200/act.\ UTC d)",
    "native_window_exceeds_200_per_day": r"Uncapped ($W{=}20$k, $>200$/d)",
}
la_max_ds = la_df[la_df["dataset"].isin(DS7)].groupby("method")["max_labels_in_single_utc_day"].max()
rows_s5 = []
for m in BBA_METHODS:
    if m not in la_mean.index:
        continue
    r = la_mean.loc[m]
    raw_tier = la_df[la_df["method"] == m]["budget_protocol_tier"].iloc[0]
    tier = TIER_DISPLAY.get(raw_tier, raw_tier.replace("_", " "))
    pk = la_max_ds.loc[m] if m in la_max_ds.index else r["max_labels_in_single_utc_day"]
    rows_s5.append(
        f"{MNAME.get(m, m)} & {tier} & {r['analyst_decisions']:,.0f} & {r['queried_flows']:,.0f} & "
        f"{r['propagated_flows']:,.0f} & {r['unique_flows_used_any_update']:,.0f} & "
        f"{r['labels_per_cal_day']:.1f} & {pk:,.0f} & {r['unique_flows_per_cal_day']:,.1f} & {r['incorrect_propagated_labels']:,.1f}\\\\"
    )
rows_s5.append(r"\midrule")
rows_s5.append(
    r"\multicolumn{10}{@{}l}{\textit{Outside hard per-UTC-day $\le 200$ cap (native $W{=}20$k window: stream-average 200/active UTC day and uncapped):}}\\"
)
for m in NATIVE_WIN_SSF_METHODS:
    if m not in la_mean.index:
        continue
    r = la_mean.loc[m]
    raw_tier = la_df[la_df["method"] == m]["budget_protocol_tier"].iloc[0]
    tier = TIER_DISPLAY.get(raw_tier, raw_tier.replace("_", " "))
    pk = la_max_ds.loc[m] if m in la_max_ds.index else r["max_labels_in_single_utc_day"]
    rows_s5.append(
        f"{MNAME.get(m, m)} & {tier} & {r['analyst_decisions']:,.0f} & {r['queried_flows']:,.0f} & "
        f"{r['propagated_flows']:,.0f} & {r['unique_flows_used_any_update']:,.0f} & "
        f"{r['labels_per_cal_day']:.1f} & {pk:,.0f} & {r['unique_flows_per_cal_day']:,.1f} & {r['incorrect_propagated_labels']:,.1f}\\\\"
    )
write_tab(
    SUPP, "s5_label_accounting.tex", "llcccccccc",
    r"Method & Budget tier & Decisions & Queried & Propagated & Unique used & Dec./UTC d & Max/UTC d & Flows/UTC d & Wrong prop.",
    rows_s5,
)

# S6: Temporal validation on saved stream replays separated by feedback mode
S6_SECTIONS = [
    (
        r"\multicolumn{10}{@{}l}{\textit{Panel A: Group-decision feedback ($\le 200$ group decisions/UTC day; daily UTC update boundary)}}\\",
        [
            ("ERNP_grp", r"\textbf{ERNP} (group decisions)"),
            ("ERNP_strict200", r"\textbf{ERNP} (capped $\le 200$ training flows/d)$^\ddagger$"),
            ("SLAD_ben_grp", r"SLAD-Ben (static / group)"),
            ("KDE_ben_grp", r"KDE-Ben (group)"),
            ("GMM_ben_grp", r"GMM-Ben (group)"),
            ("SSF_grp", r"SSF, group labels (MinMax)"),
        ],
    ),
    (
        r"\midrule" + "\n" + r"\multicolumn{10}{@{}l}{\textit{Panel B: Strict zero-propagation per-flow or zero-label ($\le 200$ individual flows/UTC day; daily UTC boundary)}}\\",
        [
            ("ERNP_zeroprop", r"\textbf{ERNP} (strict zero-prop., $\le 200$ flows/d)$^\dagger$"),
            ("KDE_ben_flow", r"KDE-Ben-Flow (static / $\le 200$ flows/d)"),
            ("SLAD_static", r"SLAD (static, 5 configs)"),
            ("SLAD_ben_flow", r"SLAD-Ben-Flow (static / $\le 200$ flows/d)"),
            ("kNN_static", r"$k$NN (static reference)"),
            ("GMM_ben_flow", r"GMM-Ben-Flow (static / $\le 200$ flows/d)"),
            ("CADE", r"CADE (MAD / 1\% anchor FPR)"),
            ("AE_static", r"Autoencoder (static reference)"),
            ("MemStream", r"MemStream (self-updating)"),
            ("SSF_daily_hard200", r"SSF (daily hard cap $\le 200$ flows/UTC d)"),
            ("Trident_all", r"Trident (SPOT / 1\% FPR / online adapt)"),
            ("Trident_static", r"Trident (static SPOT / 1\% FPR)"),
            ("GBM_AL_flow", r"GBM+AL-Flow (no prior, $\le 200$ flows/d)"),
            ("OWAD", r"OWAD (daily hard cap $\le 200$ flows/UTC d)"),
            ("IForest_static", r"Isolation Forest (static reference)"),
        ],
    ),
    (
        r"\midrule" + "\n" + r"\multicolumn{10}{@{}l}{\textit{Native $W{=}20$k update-window boundary reference (stream-average 200 labels/active UTC day):}}\\",
        [
            ("SSF_W20k_winboundary", r"SSF (MinMax, $W{=}20$k, window-boundary split)"),
        ],
    ),
]
epiv = early_df.set_index(["dataset", "family"])
rows_s6 = []
for sec_hdr, fam_items in S6_SECTIONS:
    rows_s6.append(sec_hdr)
    for fm, fm_disp in fam_items:
        cells = [f"{epiv.loc[(d, fm), 'F1_mean']:.3f}" for d in DS7]
        m_val = np.mean([epiv.loc[(d, fm), "val_F1_mean"] for d in DS7])
        m_tst = np.mean([epiv.loc[(d, fm), "F1_mean"] for d in DS7])
        nc = int(epiv.loc[("CIDDS_ctx", fm), "n_candidates_mean"])
        rows_s6.append(f"{fm_disp} ({nc}) & " + " & ".join(cells) + f" & {m_val:.3f} & {m_tst:.3f}\\\\")
write_tab(
    SUPP, "s6_early_calibration.tex", "lccccccccc",
    r"Family (\# cands.) & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & $S_{\mathrm{val}}$ F1 & $S_{\mathrm{test}}$ F1",
    rows_s6,
)

# S7: Per-family unseen attack detection (ERNP-Group, ERNP-Flow, SSF-MM, CADE-T1, KDE-Ben-Grp)
fam_u = fam_df[(fam_df["is_unseen"] == True) & (fam_df["dataset"].isin(DS7))]
fpiv = fam_u.set_index(["dataset", "family", "method"])
u_pairs = fam_u[["dataset", "family", "n_stream_flows_mean"]].drop_duplicates(["dataset", "family"]).sort_values(["dataset", "family"])
rows_s7 = []
for _, row in u_pairs.iterrows():
    ds, fm, nf = row["dataset"], row["family"], row["n_stream_flows_mean"]
    fm_clean = str(fm).replace("_", r"\_").replace("&", r"\&")
    vals = []
    for m in ["ernp_K5A", "ernp_uncert_K5A", "ssf_causal_mm", "cade_t1", "kde_ben_grp"]:
        if (ds, fm, m) in fpiv.index:
            r = fpiv.loc[(ds, fm, m)]
            vals.append(f"{r['first_period_recall_mean']:.2f} / {r['whole_stream_recall_mean']:.2f}")
        else:
            vals.append("--")
    # Also ERNP-Group 1st-period @1%
    fp1 = fpiv.loc[(ds, fm, "ernp_K5A"), "first_period_at1fpr_mean"] if (ds, fm, "ernp_K5A") in fpiv.index else np.nan
    s_fp1 = f"{fp1:.2f}" if not np.isnan(fp1) else "--"
    rows_s7.append(f"{DSN[ds]} & {fm_clean} & {nf:,.0f} & " + " & ".join(vals) + f" & {s_fp1}\\\\")
write_tab(
    SUPP, "s7_per_family.tex", "llccccccc",
    r"Dataset & Unseen family & Flows & ERNP (1st/all) & ERNP-unc.\ (1st/all) & SSF-MM (1st/all) & CADE-T1 (1st/all) & KDE-Ben (1st/all) & ERNP 1st@1\%",
    rows_s7,
)

# S8: CTU-13 Verified Normal vs Unverified Background across detectors
rows_s8 = []
for m in ["ernp_K5A", "ernp_uncert_K5A", "abl_evid_rep_K5A", "ssf_causal_mm", "ssf_causal", "kde_ben_grp", "gmm_ben_grp", "slad_ben_grp", "cade_t1", "owad_lr3", "memstream_rnd", "trident", "knn"]:
    if m not in ctu_df.index:
        continue
    r = ctu_df.loc[m]
    rows_s8.append(
        f"{MNAME.get(m, m)} & {100*r['FPR_verified_normal_mean']:.2f} & {100*r['FPR_unverified_background_mean']:.2f} & "
        f"{100*r['FPR_combined_assumed_benign_mean']:.2f} & {r['F1_verified_normal_vs_botnet_mean']:.3f} & "
        f"{r['AUROC_verified_normal_vs_botnet_mean']:.3f}\\\\"
    )
write_tab(
    SUPP, "s8_ctu13_normal.tex", "lccccc",
    r"Method & FPR Verified Normal (\%) & FPR Background (\%) & FPR Combined (\%) & F1 (Verified Normal vs.\ Botnet) & AUROC (Verified Normal)",
    rows_s8,
)

# S9: 6-Hyperparameter sensitivity sweep across 7 datasets (5 seeds)
SENS_LIST = [
    ("sens_rho0.1_K5A", r"Swap prob.\ $\rho=0.1$"),
    ("sens_rho0.2_K5A", r"Swap prob.\ $\rho=0.2$"),
    ("sens_rho0.5_K5A", r"Swap prob.\ $\rho=0.5$"),
    ("sens_K1_A", r"Prior draws $K=1$"),
    ("sens_K2_A", r"Prior draws $K=2$"),
    ("sens_K3_A", r"Prior draws $K=3$"),
    ("sens_K10_A", r"Prior draws $K=10$"),
    ("sens_mass0.25_K5A", r"Prior ratio $m=0.25$"),
    ("sens_mass0.5_K5A", r"Prior ratio $m=0.5$"),
    ("sens_mass2_K5A", r"Prior ratio $m=2.0$"),
    ("sens_eps0.5_K5A", r"Bandwidth $0.5\,\epsilon$"),
    ("sens_eps2_K5A", r"Bandwidth $2.0\,\epsilon$"),
    ("sens_fpr0.005_K5A", r"Anchor target FPR $0.5\%$"),
    ("sens_fpr0.02_K5A", r"Anchor target FPR $2.0\%$"),
    ("sens_drop0_K5A", r"Drop threshold $0$ (keep all)"),
    ("sens_drop1e4_K5A", r"Drop threshold $10^{-4}$"),
    ("sens_drop1e2_K5A", r"Drop threshold $10^{-2}$"),
    ("ernp_min1_K5A", r"Single-alert period queried ($\ge 1$)"),
    ("ernp_dedup_K5A", r"Deduplicated retraction set $\mathcal{E}_t$"),
    ("ernp_win10k_K5A", r"Windowed retraction set ($|\mathcal{E}_t|\le 10$k)"),
    ("ernp_epsdrift_K5A", r"Adaptive bandwidth $\epsilon_t$"),
]
spiv_d = sens_df.set_index(["dataset", "method"])
rpiv_d = rapid_df.set_index(["dataset", "method"])
rows_s9 = []
for m, lab in SENS_LIST:
    deltas = []
    for ds in DS7:
        f_ref = get_abl_f1(ds, "ernp_K5A")
        f_m = get_abl_f1(ds, m)
        deltas.append(f_m - f_ref)
    rows_s9.append(f"{lab} & " + " & ".join(f"{v:+.3f}" for v in deltas) + f" & {np.mean(deltas):+.3f}\\\\")
write_tab(
    SUPP, "s9_sensitivity_6params.tex", "lcccccccc",
    r"Hyperparameter / design variant & CIDDS & ToN & CIC17 & CIC18 & CTU-13 & SIMARGL$^*$ & APPRAISE & Mean $\varDelta$F1",
    rows_s9,
)

# S10: Completed 5-seed Label Noise study; S11: Completed 5-seed Delay and 4h Cadence study
sec_piv = sec5_df.set_index(["study", "dataset", "method"])
rows_s10 = []
for ds in ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18"]:
    c_e5 = sec_piv.loc[("rq5_label_noise_5seeds", ds, "ernp_N5_K5A")]
    c_e10 = sec_piv.loc[("rq5_label_noise_5seeds", ds, "ernp_N10_K5A")]
    c_e20 = sec_piv.loc[("rq5_label_noise_5seeds", ds, "ernp_N20_K5A")]
    c_smm = sec_piv.loc[("rq5_label_noise_5seeds", ds, "ssf_causal_mm_N10")]
    c_sz = sec_piv.loc[("rq5_label_noise_5seeds", ds, "ssf_causal_N10")]
    c_ow = sec_piv.loc[("rq5_label_noise_5seeds", ds, "owad_lr3_N10")]
    rows_s10.append(
        f"{DSN_LONG[ds]} & {c_e5['F1_mean']:.3f}$\\pm${c_e5['F1_std']:.3f} & "
        f"{c_e10['F1_mean']:.3f}$\\pm${c_e10['F1_std']:.3f} & {c_e20['F1_mean']:.3f}$\\pm${c_e20['F1_std']:.3f} & "
        f"{c_smm['F1_mean']:.3f}$\\pm${c_smm['F1_std']:.3f} & {c_sz['F1_mean']:.3f}$\\pm${c_sz['F1_std']:.3f} & "
        f"{c_ow['F1_mean']:.3f}$\\pm${c_ow['F1_std']:.3f}\\\\"
    )
write_tab(
    SUPP, "s10_label_noise.tex", "lcccccc",
    r"Dataset & ERNP ($p{=}5\%$) & ERNP ($p{=}10\%$) & ERNP ($p{=}20\%$) & SSF-MM ($p{=}10\%$) & SSF-$z$ ($p{=}10\%$) & OWAD ($\mathrm{lr}{=}10^{-3}, p{=}10\%$)",
    rows_s10,
)

rows_s11_dc = []
for ds in ["CIDDS_ctx", "ToN_ctx", "CIC18"]:
    d1_e = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "ernp_D1_K5A")]
    d2_e = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "ernp_D2_K5A")]
    p4_e = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "ernp_P4_K5A")]
    d1_s = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "ssf_causal_mm_D1")]
    p4_s = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "ssf_causal_mm_P4")]
    p4_o = sec_piv.loc[("rq5_delay_and_cadence_5seeds", ds, "owad_lr3_P4")]
    rows_s11_dc.append(
        f"{DSN_LONG[ds]} & {d1_e['F1_mean']:.3f}$\\pm${d1_e['F1_std']:.3f} & "
        f"{d2_e['F1_mean']:.3f}$\\pm${d2_e['F1_std']:.3f} & {p4_e['F1_mean']:.3f}$\\pm${p4_e['F1_std']:.3f} & "
        f"{d1_s['F1_mean']:.3f}$\\pm${d1_s['F1_std']:.3f} & {p4_s['F1_mean']:.3f}$\\pm${p4_s['F1_std']:.3f} & "
        f"{p4_o['F1_mean']:.3f}$\\pm${p4_o['F1_std']:.3f}\\\\"
    )
write_tab(
    SUPP, "s11_delay_cadence.tex", "lcccccc",
    r"Dataset & ERNP ($D{=}1$\,d) & ERNP ($D{=}2$\,d) & ERNP (4\,h) & SSF-MM ($D{=}1$\,d) & SSF-MM (4\,h) & OWAD ($\mathrm{lr}{=}10^{-3}$, 4\,h)",
    rows_s11_dc,
)

# S12: Full-scale CIC17_full (2.1M) and CIC18_x10 (4M)
rows_s12 = []
for m in ["ernp_K5A", "abl_evid_rep_K5A", "ernp_B25_S200_K5A", "ernp_F200_K5A", "kde_ben_grp", "gmm_ben_grp", "ssf_causal_mm", "ssf_causal", "cade_t1", "slad", "knn", "owad_lr3", "memstream_rnd", "trident_t1"]:
    c17 = sec_piv.loc[("scale_full_and_x10", "CIC17_full", m)]
    c18 = sec_piv.loc[("scale_full_and_x10", "CIC18_x10", m)]
    rows_s12.append(
        f"{MNAME.get(m, m)} & {int(c17['F1_count'])} & {c17['F1_mean']:.3f}$\\pm${c17['F1_std']:.3f} & {c17['MCC_mean']:.3f} & "
        f"{int(c18['F1_count'])} & {c18['F1_mean']:.3f}$\\pm${c18['F1_std']:.3f} & {c18['MCC_mean']:.3f}\\\\"
    )
write_tab(
    SUPP, "s12_full_scale.tex", "lcccccc",
    r" & \multicolumn{3}{c}{Unsampled CIC-IDS2017 (2.1M flows)} & \multicolumn{3}{c}{Tenfold CSE-CIC-IDS2018 (4.0M flows)}\\"
    "\n" + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\n"
    r"Method & Seeds & F1 & MCC & Seeds & F1 & MCC",
    rows_s12,
)

# Write standalone Supplementary Material LaTeX file: IEEE_ACCESS_v1/supplementary_v1.tex
supp_tex = r"""\documentclass[10pt]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,multirow,tabularx,graphicx,array}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thetable}{S\arabic{table}}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{14pt}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother
\renewcommand{\topfraction}{0.95}
\renewcommand{\bottomfraction}{0.95}
\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.80}
\newsavebox{\fitboxbox}
\newcommand{\fitbox}[2]{\sbox{\fitboxbox}{#2}%
  \ifdim\wd\fitboxbox>#1\resizebox{#1}{!}{\usebox{\fitboxbox}}\else\usebox{\fitboxbox}\fi}
\newcommand{\varDeltaSym}{\ensuremath{\Delta}}

\title{\textbf{Supplementary Material for:\\Evidence-Retracted Novelty Priors for Unseen-Family Network Intrusion Detection under Benign Drift}}
\author{Anh Nguyen Thi Dieu, An Vo Le Thien, and Hieu Le Ngoc}
\date{}

\begin{document}
\maketitle

This supplementary document provides complete method configurations, per-dataset comparator before/after tables, online operating-point versus retrospective 1\% stream-benign ROC metrics, two-sided statistical test panels ($n=7$ datasets and $n=6$ merged-testbed blocks) with paired bootstrap effect sizes, full 7-field label accounting, blind early-slice hyperparameter calibration, per-family unseen-attack recall across all 41 unseen families, CTU-13 verified-normal audits, six-parameter sensitivity sweeps, five-seed label-noise/delay/cadence tables, and full-scale (2.1M and 4.0M flow) evaluations.

\section*{S1. Method Configurations}
\begin{table}[htbp]
\centering
\caption{Complete configuration of ERNP, its equal-flow-budget controls, and all evaluated baselines in the predict-then-update complete-flow replay protocol ($B=200$ queries/day unless noted).}
\label{tab:s1_config}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{P{2.9cm}P{5.8cm}P{3.1cm}P{4.3cm}}
\toprule
Method & Model and training & Decision rule & Stream adaptation \& budget tier \\
\midrule
\textbf{ERNP} ($B{=}200$ groups) & $K=5$ histogram GBDT models (300 trees, $\mathrm{lr}=0.1$), one independent feature-swap draw ($\rho=0.3, m=1$) per model; bandwidth $\epsilon$: 90th-pct benign anchor 1-NN distance; windows: 80k benign, 40k attack (all anchor attacks $\le 10$k + uniform confirmed attacks) & Mean logit $s_t>\tau$ ($\tau$: 99th pct on anchor holdout benign, fixed) & $\le B$ mini-batch $k$-means alert groups/day; 1 centroid-nearest rep.\ labeled and propagated to group \\
\textbf{ERNP, uncertainty / rep.-only} ($\le 200$ flows) & Identical $K=5$ histogram GBDT density-ratio ensemble, feature-swap novelty prior, and $\epsilon$-retraction (unchanged ERNP detector) & Same fixed $\tau$ at 1\% anchor holdout FPR & Equal-flow-budget controls: strict $\le 200$ individual flows/day (uncertainty near $\tau$ or cluster reps only; zero cluster propagation) \\
KDE-Ben / GMM-Ben & Confirmed-benign-only log-density estimator (Gaussian KDE with median 10-NN anchor bandwidth, $\le 16{,}384$ ref.\ flows, or 16-component full-covariance GMM, $\mathrm{reg}=10^{-2}$, $\le 25{,}000$ ref.\ flows, on standardized features) & $-\log \hat p_t(x)>\tau$ at 1\% anchor holdout FPR & Refitted on anchor benign + confirmed benign groups ($\le 200$ group decisions/day; flow variants use $\le 200$ flows/day) \\
SLAD / SLAD-Ben & Clean-room PyTorch port of Scale-Learning Anomaly Detection (ICML 2023; 20 random subspaces, $128$-dim distribution-alignment network) & Scale-alignment anomaly score $>\tau$ at 1\% anchor FPR & Static anchor benign or refitted per period on confirmed benign groups/flows \\
SSF ($z$-score / MinMax) & Official AE-classifier (InfoNCE temp.\ 0.02 + BCE; SGD $\mathrm{lr}=10^{-3}$, batch 128, 200 init.\ epochs, 20 or 180 window epochs); MinMax $[0,1]$ (authors' default) or $z$-score & Classifier probability $p>0.5$ & $\le 200$ strategic active flow labels/day + drift-triggered pseudo-labels; causal predict-then-update \\
CADE (1\% FPR / MAD) & Contrastive autoencoder $d$-64-32-16 (Adam $\mathrm{lr}=10^{-4}$, 250 epochs, margin 10, $\lambda_1=0.1$) & Calibrated 1\% anchor FPR or MAD $>3.5$ & Static open-set drift detector trained on anchor \\
OWAD ($\mathrm{lr}{=}10^{-3}$ / $10^{-5}$) & Official autoencoder + ShiftHunter permutation test ($p<0.05$), explainer and adapter; Adam $\mathrm{lr}=10^{-3}$ or $10^{-5}$ & Score $>\tau$ at 1\% anchor FPR & $\le 200$ explained shift flows/day when normality shift is detected \\
MemStream (random / chron.\ mem.) & Official memory-augmented AE ($N=2048$ memory slots, 5000 epochs, $\mathrm{lr}=10^{-2}$, admission $\beta=0.1$); random or chronological anchor memory & Score $>\tau$ at 1\% anchor FPR & Self-updating memory from accepted unlabeled stream traffic (0 analyst labels) \\
Trident (SPOT / 1\% FPR / Adapt) & Per-class autoencoders $d$-256-128-64-32 (Adam $\mathrm{lr}=10^{-2}$, 10 epochs) & Per-class SPOT/EVT ($q=0.05$, 85th-pct fallback) or 1\% anchor FPR & Static or adapted online with $\le 200$ queried flows/day (Trident-Adapt) \\
$k$NN / AE / IForest & 5-NN distance, $d$-64-32-64-$d$ AE, or 100-tree Isolation Forest on anchor benign & Score $>\tau$ at 1\% anchor FPR & Static classical anomaly references (0 online labels) \\
\bottomrule
\end{tabularx}
\end{table}

\section*{S2. Comparator Configurations and Operating vs.\ Retrospective Metrics}
\begin{table}[htbp]
\centering
\caption{Per-dataset 5-seed mean F1 across original and protocol-rescued comparator configurations, density baselines, and ERNP budget modes ($^*$SIMARGL filtered policy). The bottom three rows report native-window ($W=20$k) SSF configurations outside the hard per-UTC-day $\le 200$ budget cap: the pro-rata window budget averaging 200 labels/active UTC day across the stream (peaking at 286--727 queries on single high-volume UTC days; Table~S5) and the two uncapped native-window references ($^\dagger$evaluated on the four testbed streams, averaging 379.0 labeled flows/UTC day).}
\label{tab:s2_bba}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s2_before_after.tex}}
\end{table}

\clearpage
\begin{table}[htbp]
\centering
\caption{Operating-point versus retrospective nominal $\le 1\%$ stream-benign FPR ceiling metrics and per-dataset first-period unseen-attack recall across 5 seeds ($^*$SIMARGL filtered policy). (a) Seven-dataset means across the online anchor-holdout operating point ($\tau$, reporting both whole-stream FPR and first-period benign FPR on the periods where unseen families first appear) and the retrospective nominal $\le 1\%$ stream-benign FPR ceiling ($\tau_{1\%}$, strict $\hat s>q_{0.99}$ rule, reporting realized stream-benign FPR alongside precision, recall, and 7-dataset mean $\pm$ across-seed SD of unseen-attack recall; on 6/7 datasets realized FPR is $1.000\%$ with zero ties, whereas discrete GBDT leaf ties on NF-ToN-IoT-v3 yield 5-seed mean realized FPR of $0.802\%$ for group ERNP---as low as $0.101\%$ with $2{,}082$ tied benign flows on seed~1---and $0.846\%$ for uncertainty ERNP). (b) Per-dataset first-period family-macro unseen-attack recall ($\text{mean}\pm\text{SD}$ across the 5 seeds of each dataset at online operating point $\tau$, alongside 7-dataset means at $\tau$ and $\tau_{1\%}$).}
\label{tab:s3_opretro}
\footnotesize
\textit{(a) Seven-dataset operating ($\tau$) vs.\ retrospective nominal $\le 1\%$ stream-benign ceiling ($\tau_{1\%}$) summary (unseen recall shown as 7-dataset mean $\pm$ across-seed SD)}\\[2pt]
\fitbox{\textwidth}{\input{supp_tables/s3_op_vs_retro1fpr.tex}}\\[6pt]
\textit{(b) Per-dataset first-period family-macro unseen-attack recall at $\tau$ (5-seed $\text{mean}\pm\text{SD}$ per dataset)}\\[2pt]
\fitbox{\textwidth}{\input{supp_tables/s3b_first_period_per_dataset.tex}}
\end{table}

\clearpage
\section*{S3. Two-Sided Statistical Tests, Label Accounting, and Temporal Validation}
\begin{table}[htbp]
\centering
\caption{Two-sided Wilcoxon signed-rank tests, Holm-adjusted $p$-values, Friedman ranks, and paired 95\% bootstrap confidence intervals on $n=7$ datasets and $n=6$ testbed-merged blocks (averaging CIC-IDS2017 and CSE-CIC-IDS2018 into one CIC block) for whole-stream F1 and first-period family-macro unseen-attack recall (at $\tau$ and nominal $\le 1\%$ ceiling $\tau_{1\%}$). Each panel selects the strongest valid representative by 7-dataset F1 per comparator family under the panel's budget: both the group-budget panels (testing ERNP, $B{=}200$ groups) and the matched $\le 200$ flows/day panels (testing ERNP, uncertainty, $\le 200$ flows, as plotted in Figure~2) include static Trident (SPOT/EVT, F1 $0.611$), with an explicit sensitivity line showing online Trident-Adapt ($\le 200$ flows/day, F1 $0.391$). Excluding CTU-13 ($n=6$ remaining datasets), matched-flow F1 Friedman $p=0.003565$ (ERNP, uncertainty rank $2.50$, mean F1 $0.879$). Because $n=7$ bounds two-sided Wilcoxon at $p_2\ge 0.0156$, 9-way Holm-adjusted $p$-values satisfy $p_{\mathrm{Holm}}\ge 0.1406$.}
\label{tab:s4_stats}
\scriptsize\fitbox{\textwidth}{\input{supp_tables/s4_stats_twosided.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Label accounting audit averaged across the seven datasets (5 seeds per dataset), including \emph{Max/UTC d} (maximum queries attributed to any single UTC calendar date across datasets). Every daily-window method within the primary panels obeys the hard $\le 200$ queries/UTC-day ceiling ($\mathrm{Max/UTC\ d}\le 200$ on all 7 datasets). The bottom three rows report native-window ($W=20$k) SSF configurations outside the hard per-UTC-day cap: pro-rata window budgeting averages 200.0 labels/active UTC day over the trace but reaches 286--727 queries on peak UTC days (286 on CIC-IDS2017, 360 on NF-ToN-IoT-v3, up to 727 on APPRAISE), while uncapped native windows average 434.0 and 379.0$^\dagger$ labels/UTC day ($^\dagger$four testbed streams). For benign-only \emph{-Ben} models, \emph{Propagated}, \emph{Unique used}, and \emph{Flows/UTC d} count only confirmed-benign flows retained for training.}
\label{tab:s5_accounting}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s5_label_accounting.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Temporal validation on saved stream replays ($S_{\mathrm{val}}\to S_{\mathrm{test}}$, 5 seeds per dataset; $^*$SIMARGL filtered policy), separated strictly by feedback mode so group-propagated and zero-propagation candidates are never mixed within a row. For each dataset and seed, one candidate per family is selected by F1 on the early post-anchor slice $S_{\mathrm{val}}$ (first $\lceil 20\%\rceil$ of update periods, breaking ties by MCC and AUROC) and evaluated on the disjoint remaining periods $S_{\mathrm{test}}$. Panels A and B align $S_{\mathrm{val}}/S_{\mathrm{test}}$ strictly on daily UTC update boundaries (excluding native $W{=}20$k SSF so no boundary cuts inside a 20{,}000-flow window) and include fixed zero-label references ($k$NN, AE, IForest); the bottom reference row evaluates pro-rata native-window SSF split strictly on whole 20{,}000-flow update-window boundaries. $^\dagger$Strict zero-propagation ERNP selects among 3 per-flow candidates (uncertainty selected in 16/35 runs, rep.-only in 16/35, top-score in 3/35; zero propagation in 35/35). $^\ddagger$Capped $\le 200$ training-flows/day ERNP selects zero-propagation candidates in 21/35 runs and capped group propagation in 14/35.}
\label{tab:s6_calib}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s6_early_calibration.tex}}
\end{table}

\clearpage
\section*{S4. Per-Family Unseen-Attack Recall and CTU-13 Verified Normal Audit}
\begin{table}[htbp]
\centering
\caption{First-period and whole-stream operating recall on all 41 unseen attack families across the seven datasets (5-seed means; $^*$SIMARGL filtered policy), alongside ERNP's first-period recall at the retrospective 1\% stream-benign threshold.}
\label{tab:s7_family}
\scriptsize\fitbox{\textwidth}{\input{supp_tables/s7_per_family.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{CTU-13 ground-truth verification audit separating verified Normal flows from unverified Background flows (5 seeds).}
\label{tab:s8_ctu}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s8_ctu13_normal.tex}}
\end{table}

\clearpage
\section*{S5. Six-Parameter Sensitivity, 5-Seed Noise/Delay/Cadence, and Full-Scale Streams}
\begin{table}[htbp]
\centering
\caption{Six-parameter sensitivity sweep and structural checks across all seven datasets (5 seeds; $\Delta$F1 relative to ERNP; $^*$SIMARGL filtered policy).}
\label{tab:s9_sens}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s9_sensitivity_6params.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Completed 5-seed evaluations under random analyst label-flip noise $p\in\{5\%,10\%,20\%\}$ (F1 $\text{mean}\pm\text{SD}$).}
\label{tab:s10_noise}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s10_label_noise.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Completed 5-seed evaluations under feedback delay $D\in\{1,2\}$ days and 4\,h update cadence within $B=200$/day (F1 $\text{mean}\pm\text{SD}$).}
\label{tab:s11_delay}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s11_delay_cadence.tex}}
\end{table}

\begin{table}[htbp]
\centering
\caption{Full-scale unsampled CIC-IDS2017 (2.1M flows; 5 seeds for ERNP variants, 3 seeds for baselines) and tenfold CSE-CIC-IDS2018 (4.0M flows; 3 seeds across all methods due to multi-hour runtime).}
\label{tab:s12_scale}
\footnotesize\fitbox{\textwidth}{\input{supp_tables/s12_full_scale.tex}}
\end{table}

\end{document}
"""
(PAPER / "supplementary_v1.tex").write_text(supp_tex, encoding="utf-8")

# Record SHA-256 provenance of every input report
manifest = {}
for p in sorted(list(REV.glob("*.csv")) + [REP / "benchmark_revision_summary.csv", REP / "sota_fidelity.json"]):
    manifest[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
(PAPER / "table_sources_v1.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print(f"Successfully generated {len(list(OUT.glob('*_v1.tex')))} main tables and {len(list(SUPP.glob('*.tex')))} supplementary tables.")
