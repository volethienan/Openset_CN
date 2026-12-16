"""Comprehensive Post-Hoc Evaluation & Statistical Report Generator (`exp/reports/access_rev/`).

Generates self-contained CSV/JSON artifacts covering all evaluation panels and diagnostics:
  1. `baseline_before_after.csv`             : Original vs protocol-calibrated comparator configurations.
  2. `label_accounting_audit.csv`            : 7-field label accounting + matched-budget vs native-window tiers.
  3. `dev_vs_excluded_panels.csv`            : Separate panels for Dev (3) vs Excluded (4), whole-stream & first-period mean±SD.
  4. `early_slice_calibration.csv` & `.json` : Blind early-slice calibration S_val -> disjoint S_test across detector families.
  5. `statistical_tests_two_sided.csv`       : Two-sided Wilcoxon + Holm + Friedman at n=7 datasets and CIC-merged n=6 blocks.
  6. `paired_effect_sizes.csv`               : Paired mean differences + 95% bootstrap CIs on whole-stream & first-period metrics.
  7. `operating_vs_retrospective_1fpr.csv`   : Online anchor-holdout threshold vs retrospective 1% stream-benign ROC diagnostic.
  8. `per_family_detection.csv`              : Per-attack-family whole-stream & first-period recall across seeds.
  9. `retraction_b25_b200.csv`               : 3-part retraction ladder + fixed-schedule replays at B=25 and B=200.
 10. `retraction_distance_regions.csv`       : Pre-period E_{t-1} 4-region distance diagnostic over all seeds ({0}, (0,eps], (eps,3eps], (3eps,inf)).
 11. `group_purity_and_eps_audit.csv`        : Per-dataset eps, P0 uniqueness, singleton vs duplicate groups, CIC18 day-count audit.
 12. `probabilistic_analyst_audit.csv`       : Realized vs theoretical ramp detection rate & payload recall for _PLin / _PLog / _R*.
 13. `realism_and_simargl_summary.csv`       : Whole-stream & first-period metrics on CIC17_compctx, CIC17_startctx, CIC17_unif, SIMARGL_all.
 14. `hyperparameter_sensitivity_6params.csv`: Full 6-parameter sensitivity (rho, K, m, eps, tau, drop_thr) + clf + prior/retr ablations across 7 datasets x 5 seeds.
 15. `rapid_drift_and_mechanism_checks.csv`  : Rapid benign drift mitigations + dedup/noexact/min1/analytic/benign_only checks.
 16. `poisoning_and_camouflage_summary.csv`  : Complete RQ2 poisoning & camouflage summary across ERNP variants and baselines.
 17. `completed_5seed_secondary_tables.csv`  : Completed 5-seed CIC17_full, 3-seed CIC18_x10, 5-seed RQ3 budget, and 5-seed RQ5 noise/delay/cadence.
 18. `ablation_tests_two_sided.csv`          : Exact unrounded ΔF1/ΔMCC, raw vs 3-decimal sign counts, two-sided Holm p & 95% CIs.
 19. `paired_effect_sizes_per_dataset.csv`   : Within-dataset 5-seed paired differences & 95% CIs across comparators.
 20. `ctu13_verified_normal_audit.csv`       : CTU-13 FPR/F1/AUROC on verified 'normal' flows vs unverified 'background' flows.

Usage:
  python exp/access_rev_report.py [--seeds 0 1 2 3 4] [--skip-distance]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import MiniBatchKMeans

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import common
from evaluate import collect, seeded_name, metric_labels
from inference import stats, holm, signed_rank

MAIN7 = ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "CTU13", "SIMARGL", "APPRAISE"]
DEV3 = ["CIDDS_ctx", "ToN_ctx", "CIC18"]
EXCL4 = ["CIC17", "CTU13", "SIMARGL", "APPRAISE"]
NO_CTU6 = ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "SIMARGL", "APPRAISE"]

CANDIDATE_FAMILIES = {
    # --- Feedback-mode-separated families (daily UTC period boundaries, zero mid-window slicing) ---
    # Group-decision feedback mode (<= 200 group decisions/UTC day):
    "ERNP_grp": [
        "ernp_K5A", "ernp_K5",
        "sens_K1_A", "sens_K3_A",
        "sens_eps0.5_K5A",
    ],
    "KDE_ben_grp": ["kde05_ben_grp", "kde_ben_grp", "kde20_ben_grp"],
    "GMM_ben_grp": ["gmm8_ben_grp", "gmm_ben_grp", "gmm32_ben_grp", "gmmdiag_ben_grp"],
    "SLAD_ben_grp": ["slad", "slad_ben_grp"],
    "SLAD_ben_grp_fixed": ["slad_ben_grp"],
    "SSF_grp": ["ssf_causal_mm_G"],
    "ERNP_strict200": ["ernp_F200_K5A", "ernp_B25_S200_K5A", "abl_evid_rep_K5A", "ernp_topal_K5A", "ernp_uncert_K5A"],
    # Strict zero-propagation per-flow & zero-label mode (<= 200 individual flows/UTC day, daily UTC boundaries):
    "ERNP_zeroprop": ["abl_evid_rep_K5A", "ernp_topal_K5A", "ernp_uncert_K5A"],
    "KDE_ben_flow": ["kde_static", "kde_ben_flow"],
    "KDE_ben_flow_fixed": ["kde_ben_flow"],
    "GMM_ben_flow": ["gmm_static", "gmm_ben_flow"],
    "GMM_ben_flow_fixed": ["gmm_ben_flow"],
    "SLAD_ben_flow": ["slad", "slad_ben_flow"],
    "SLAD_ben_flow_fixed": ["slad_ben_flow"],
    "kNN_static": ["knn"],
    "SLAD_static": ["slad_c10", "slad", "slad_c40", "slad_h64", "slad_h256"],
    "SSF_daily_hard200": ["ssf_causal_mm", "ssf_causal_mm_E50", "ssf_causal"],
    "OWAD": ["owad", "owad_lr4", "owad_lr3"],
    "MemStream": ["memstream_rnd", "memstream_rnd_q50", "memstream_rnd_q90", "memstream", "memstream_fn"],
    "CADE": ["cade", "cade_t1"],
    "Trident_static": ["trident", "trident_t1"],
    "Trident_all": ["trident", "trident_t1", "trident_adapt"],
    "GBM_AL_flow": ["gbm_al_uncert"],
    "AE_static": ["ae_static"],
    "IForest_static": ["iforest"],
    # Native 20,000-flow window reference evaluated strictly on 20,000-flow window boundaries (not cut mid-window):
    "SSF_W20k_winboundary": ["ssf_causal_mm_W20000_Bday"],
    # Legacy combined keys kept for backward script compatibility:
    "SSF_daily": ["ssf_causal_mm", "ssf_causal_mm_E50", "ssf_causal_mm_W20000_Bday", "ssf_causal"],
    "GMM_ben": ["gmm8_ben_grp", "gmm_ben_grp", "gmm32_ben_grp", "gmmdiag_ben_grp", "gmm_ben_flow"],
    "KDE_ben": ["kde05_ben_grp", "kde_ben_grp", "kde20_ben_grp", "kde_ben_flow"],
    "SLAD_ben": ["slad_ben_grp", "slad_ben_flow"],
}

STAT_FAMILIES = [
    (
        "headline_9comp_strongest",
        ("ernp_K5A", "ernp_uncert_K5A", "abl_evid_rep_K5A", "ernp_B25_S200_K5A", "ernp_F200_K5A"),
        ["ssf_causal", "owad_lr3", "memstream_rnd", "cade_t1", "trident", "knn", "kde_ben_grp", "gmm_ben_grp", "slad_ben_grp"],
    ),
    (
        "headline_9comp_ssf_mm",
        ("ernp_K5A",),
        ["ssf_causal_mm", "owad_lr3", "memstream_rnd", "cade_t1", "trident", "knn", "kde_ben_grp", "gmm_ben_grp", "slad_ben_grp"],
    ),
    (
        "sota5_plus_knn_6comp",
        ("ernp_K5A",),
        ["ssf_causal", "owad_lr3", "memstream_rnd", "cade_t1", "trident", "knn"],
    ),
    (
        "matched_flow_le200_9comp_strongest",
        ("ernp_uncert_K5A", "abl_evid_rep_K5A", "ernp_B25_S200_K5A", "ernp_F200_K5A"),
        ["ssf_causal", "owad_lr3", "trident", "memstream_rnd", "cade_t1", "knn", "kde_ben_flow", "gmm_ben_flow", "slad_ben_flow"],
    ),
    (
        "matched_flow_le200_9comp",
        ("ernp_uncert_K5A", "abl_evid_rep_K5A", "ernp_B25_S200_K5A", "ernp_F200_K5A"),
        ["ssf_causal", "owad_lr3", "trident_adapt", "memstream_rnd", "cade_t1", "knn", "kde_ben_flow", "gmm_ben_flow", "slad_ben_flow"],
    ),
]


def _slice_metrics(fam, score, flag, known_fams, days_arr):
    y = fam != "BENIGN"
    tp = int((flag & y).sum()); fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum()); tn = int((~flag & ~y).sum())
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    f1 = 2 * P * R / max(1e-9, P + R)
    den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (float(tp) * tn - float(fp) * fn) / den if den > 0 else 0.0
    fpr = fp / max(1, fp + tn)
    try:
        auroc = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else np.nan
    except Exception:
        auroc = np.nan
    unk = y & ~np.isin(fam, list(known_fams))
    fams_u = sorted(set(fam[unk]))
    thr1 = float(np.quantile(score[~y], 0.99)) if (~y).any() else np.inf
    macro_zd = float(np.mean([flag[fam == z].mean() for z in fams_u])) if fams_u else np.nan
    macro_zd_1 = float(np.mean([(score[fam == z] > thr1).mean() for z in fams_u])) if fams_u else np.nan
    first_fl = []
    for z in fams_u:
        zi = np.flatnonzero(fam == z)
        first = zi[days_arr[zi] == days_arr[zi].min()]
        first_fl.append(float(flag[first].mean()))
    return dict(
        F1=float(f1), MCC=float(mcc), precision=float(P), recall=float(R), FPR=float(fpr),
        AUROC=auroc, macro_zero_day_recall=macro_zd, macro_zd_recall_at1fpr=macro_zd_1,
        macro_zd_first_period_recall=(float(np.mean(first_fl)) if first_fl else np.nan),
    )


def _protocol_tier_for_method(method, la=None):
    zero_m = (
        method in ("trident", "trident_t1", "cade", "cade_t1", "knn", "iforest", "ae_static",
                   "gmm_static", "kde_static", "slad")
        or method.startswith(("memstream", "ernp_B0", "slad_c", "slad_h"))
    )
    if zero_m:
        return "zero_online_labels"
    if "_W20000" in method and "_Bday" not in method:
        return "native_window_exceeds_200_per_day"
    if "_W20000" in method and "_Bday" in method:
        return "native_window_prorata_200_per_active_utc_day"
    if (
        method in ("ernp_F200_K5A", "ernp_B25_S200_K5A", "ernp_B25_cap200_K5A")
        or ((la or {}).get("strict_flow_budget", 0) == 200 and not (
            method.startswith(("ernp_uncert", "gbm_al_uncert", "ernp_topal", "abl_evid_rep"))
        ))
    ):
        return "strict_capped_total_flows_le_200_per_day"
    if (
        method.endswith(("_G", "_ben_grp"))
        or (method.startswith(("ernp_", "abl_", "rpl_", "sens_"))
            and not method.startswith(("ernp_uncert", "ernp_topal", "abl_evid_rep")))
    ):
        return "alert_group_decisions_le_200_per_day"
    return "matched_per_flow_le_200_per_day"


def _compute_utc_day_query_peaks(method, info, utc_days, n_cal_days):
    """Return (max_labels_in_single_utc_day, utc_days_gt_200) attributing each update's queries to its ending UTC date."""
    tier = _protocol_tier_for_method(method)
    if tier == "zero_online_labels":
        return 0, 0
    if "_W20000" in method:
        win = np.arange(len(utc_days)) // 20000
        u_wins = list(pd.unique(win))
        total_bday = 200 * n_cal_days
        per_utc = {}
        for j, w in enumerate(u_wins):
            m_w = np.where(win == w)[0]
            if "_Bday" in method:
                lb = min(((j + 1) * total_bday) // len(u_wins) - (j * total_bday) // len(u_wins), len(m_w))
            else:
                lb = min(200, len(m_w))
            end_utc = str(utc_days[m_w[-1]])
            per_utc[end_utc] = per_utc.get(end_utc, 0) + int(lb)
        if not per_utc:
            return 0, 0
        return int(max(per_utc.values())), int(sum(v > 200 for v in per_utc.values()))
    aud = info.get("audit", [])
    if aud:
        per_d = {}
        for a in aud:
            dk = str(a[0])
            per_d[dk] = per_d.get(dk, 0) + 1
        return int(max(per_d.values())), int(sum(v > 200 for v in per_d.values()))
    la = info.get("label_audit", {}) if isinstance(info.get("label_audit"), dict) else {}
    n_lab = int(la.get("analyst_decisions", info.get("labels_used", 0)))
    if n_lab <= 0:
        return 0, 0
    per_day_counts = Counter = {}
    for d in utc_days:
        dk = str(d)
        Counter[dk] = Counter.get(dk, 0) + 1
    cap_b = 25 if "_B25" in method else 200
    est_max = min(cap_b, max(Counter.values()) if Counter else cap_b, n_lab)
    return int(est_max), 0


def _reconstruct_label_audit(ds_stream, method, info, n_cal_days, utc_days=None):
    zero_m = _protocol_tier_for_method(method) == "zero_online_labels"
    if "label_audit" in info and isinstance(info["label_audit"], dict):
        la = dict(info["label_audit"])
    else:
        n_lab = 0 if zero_m else int(info.get("labels_used", 0))
        aud = info.get("audit", [])
        if aud:
            tot_mem = sum(int(a[2]) for a in aud)
            bad_prop = sum(int(a[3]) for a in aud)
            prop = max(0, tot_mem - n_lab)
            fit_f = int(info.get("flows_in_evidence", tot_mem))
            la = dict(
                analyst_decisions=n_lab, queried_flows=n_lab, propagated_flows=prop,
                flows_used_in_fit=fit_f, unique_flows_used_any_update=fit_f,
                label_budget_violations=0, incorrect_propagated_labels=bad_prop,
            )
        else:
            fit_f = 0 if zero_m else int(info.get("flows_in_evidence", n_lab))
            la = dict(
                analyst_decisions=n_lab, queried_flows=n_lab, propagated_flows=0,
                flows_used_in_fit=fit_f, unique_flows_used_any_update=fit_f,
                label_budget_violations=int("_W20000" in method and "_Bday" not in method and n_lab > 200 * n_cal_days),
                incorrect_propagated_labels=0,
            )
    u_flows = la["unique_flows_used_any_update"]
    la["labels_per_cal_day"] = round(la["analyst_decisions"] / max(1, n_cal_days), 2)
    la["unique_flows_per_cal_day"] = round(u_flows / max(1, n_cal_days), 2)
    la["budget_protocol_tier"] = _protocol_tier_for_method(method, la)
    if utc_days is not None:
        mx_d, gt200_d = _compute_utc_day_query_peaks(method, info, utc_days, n_cal_days)
        la["max_labels_in_single_utc_day"] = mx_d
        la["utc_days_gt_200"] = gt200_d
    return la


def build_label_accounting(datasets, methods, seeds, out_dir):
    rows = []
    for base in datasets:
        for s in seeds:
            sds = seeded_name(base, s)
            p_parq = common.STREAMS + f"{sds}.parquet"
            if not os.path.exists(p_parq):
                continue
            df = metric_labels(p_parq)
            anc = df.t.to_numpy() < common.anchor_end(sds, df.t.min())
            s_idx = np.flatnonzero(~anc)
            utc_days = common.stream_periods(df, s_idx, 24)
            n_days = len(pd.unique(utc_days))
            for m in methods:
                jf = common.RESULTS + f"{sds}__{m}__s{s}.json"
                if not os.path.exists(jf):
                    continue
                info = json.load(open(jf, encoding="utf-8"))
                la = _reconstruct_label_audit(sds, m, info, n_days, utc_days=utc_days)
                rows.append(dict(dataset=base, stream=sds, method=m, seed=s, calendar_days=n_days, **la))
    df_la = pd.DataFrame(rows)
    if len(df_la):
        num_c = [
            "calendar_days", "analyst_decisions", "queried_flows", "propagated_flows",
            "flows_used_in_fit", "unique_flows_used_any_update", "label_budget_violations",
            "incorrect_propagated_labels", "labels_per_cal_day", "unique_flows_per_cal_day",
            "max_labels_in_single_utc_day", "utc_days_gt_200",
        ]
        agg = df_la.groupby(["dataset", "method", "budget_protocol_tier"], as_index=False)[num_c].mean()
        agg.to_csv(out_dir + "label_accounting_audit.csv", index=False)
    return df_la


def build_early_slice_calibration(datasets, seeds, out_dir):
    """Temporal validation on saved stream replays: shared early post-anchor slice S_val (first 20% of post-anchor
    update periods, min 1 period, extended minimally if S_val contains 0 attacks so F1 is defined), locking the
    selected configuration per feedback-matched family and evaluating strictly on disjoint S_test."""
    sel_records = {}
    test_rows = []
    for base in datasets:
        for s in seeds:
            sds = seeded_name(base, s)
            p_parq = common.STREAMS + f"{sds}.parquet"
            if not os.path.exists(p_parq):
                continue
            df = metric_labels(p_parq)
            anc = df.t.to_numpy() < common.anchor_end(sds, df.t.min())
            s_idx = np.flatnonzero(~anc)
            fam = df.fam.values[s_idx]
            known = set(df.fam.values[anc & (df.fam.values != "BENIGN")])
            days = common.stream_periods(df, s_idx, 24)
            u_days = list(dict.fromkeys(days))
            if len(u_days) < 2:
                continue
            k_val = max(1, int(np.ceil(0.20 * len(u_days))))
            while k_val < len(u_days) - 1:
                val_m = np.isin(days, u_days[:k_val])
                if (fam[val_m] != "BENIGN").any():
                    break
                k_val += 1
            val_mask_day = np.isin(days, u_days[:k_val])
            test_mask_day = ~val_mask_day

            wins = np.arange(len(s_idx)) // 20000
            u_wins = list(dict.fromkeys(wins))
            has_win_split = len(u_wins) >= 2
            if has_win_split:
                kw = max(1, int(np.ceil(0.20 * len(u_wins))))
                while kw < len(u_wins) - 1:
                    vm_w = np.isin(wins, u_wins[:kw])
                    if (fam[vm_w] != "BENIGN").any():
                        break
                    kw += 1
                val_mask_win = np.isin(wins, u_wins[:kw])
                test_mask_win = ~val_mask_win

            for fam_name, cands in CANDIDATE_FAMILIES.items():
                if fam_name == "SSF_W20k_winboundary":
                    if not has_win_split:
                        continue
                    v_mask, t_mask = val_mask_win, test_mask_win
                    n_val_u, n_tot_u, b_unit = kw, len(u_wins), "20000_flow_update_window"
                else:
                    v_mask, t_mask = val_mask_day, test_mask_day
                    n_val_u, n_tot_u, b_unit = k_val, len(u_days), "utc_calendar_day"

                avail = []
                for cm in cands:
                    nf = common.RESULTS + f"{sds}__{cm}__s{s}.npz"
                    if not os.path.exists(nf):
                        continue
                    r = np.load(nf)
                    sc, fl = r["score"], r["flag"].astype(bool)
                    vm = _slice_metrics(fam[v_mask], sc[v_mask], fl[v_mask], known, days[v_mask])
                    tm = _slice_metrics(fam[t_mask], sc[t_mask], fl[t_mask], known, days[t_mask])
                    key = (
                        vm["F1"] if np.isfinite(vm["F1"]) else -1.0,
                        vm["MCC"] if np.isfinite(vm["MCC"]) else -2.0,
                        vm["AUROC"] if np.isfinite(vm["AUROC"]) else -1.0,
                    )
                    avail.append((key, cm, vm, tm))
                if not avail:
                    continue
                avail.sort(key=lambda x: x[0], reverse=True)
                _, chosen_m, best_val, locked_test = avail[0]
                sel_records[f"{sds}::{fam_name}"] = dict(
                    dataset=base, seed=s, boundary_unit=b_unit, n_total_days=n_tot_u, n_val_days=n_val_u,
                    n_candidates_evaluated=len(avail), candidates=[x[1] for x in avail],
                    selected_method=chosen_m, val_F1=round(best_val["F1"], 4), val_MCC=round(best_val["MCC"], 4),
                )
                test_rows.append(dict(
                    dataset=base, seed=s, family=fam_name, boundary_unit=b_unit, selected_config=chosen_m,
                    n_candidates=len(avail), val_days=n_val_u, test_days=n_tot_u - n_val_u,
                    val_F1=best_val["F1"], **locked_test,
                ))
    df_es = pd.DataFrame(test_rows)
    if len(df_es):
        df_es.to_csv(out_dir + "early_slice_calibration_runs.csv", index=False)
        agg = df_es.groupby(["dataset", "family"], as_index=False)[
            ["n_candidates", "val_F1", "F1", "MCC", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr"]
        ].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        agg.to_csv(out_dir + "early_slice_calibration.csv", index=False)
    with open(out_dir + "early_slice_hyperparams.json", "w", encoding="utf-8") as f:
        json.dump(dict(
            protocol="temporal_validation_on_saved_stream_replays_separated_by_feedback_mode",
            validation_slice_rule="first ceil(20% of post-anchor update periods), min 1 period, extended minimally if 0 attacks in slice, strictly < total periods",
            cic17_two_day_note="CIC17 has 2 post-anchor days: Day 1 (Thursday) serves as S_val and Day 2 (Friday) as disjoint S_test.",
            selections=sel_records,
        ), f, indent=2)
    return df_es


def build_panels_and_stats(df_main, out_dir):
    if df_main.empty:
        return
    metrics = [
        "F1", "MCC", "precision", "recall", "FPR", "AUROC", "AUPRC",
        "zero_day_recall", "zd_recall_at1fpr", "macro_zero_day_recall", "macro_zd_recall_at1fpr",
        "macro_zd_first_period_recall", "macro_zd_first_period_at1fpr", "pooled_zd_first_period_recall",
        "precision_at1fpr", "recall_at1fpr",
        "realized_fpr_at1fpr", "ties_at_1fpr_thr", "tie_frac_at_1fpr_thr",
        "first_period_benign_fpr", "first_period_realized_fpr_at1fpr",
        "macro_first_period_benign_fpr", "macro_first_period_realized_fpr_at1fpr",
    ]
    present_m = [m for m in metrics if m in df_main.columns]

    # 1. Dev (3) vs Excluded-from-initial-design (4) vs No-CTU13 (6) + Overall (7) panels with mean & SD
    panel_rows = []
    for method, grp_m in df_main.groupby("method"):
        ds_means = grp_m.groupby("dataset")[present_m].mean()
        ds_stds = grp_m.groupby("dataset")[present_m].std()
        for ds in ds_means.index:
            split_tag = "dev_initial_defaults_3" if ds in DEV3 else "excluded_from_initial_defaults_4"
            rec = dict(panel=split_tag, dataset=ds, method=method, n_seeds=int((grp_m.dataset == ds).sum()))
            for k in present_m:
                rec[f"{k}_mean"] = ds_means.loc[ds, k]
                rec[f"{k}_sd"] = ds_stds.loc[ds, k]
            panel_rows.append(rec)
        for p_name, sub_d in [
            ("SUMMARY_DEV_3", DEV3),
            ("SUMMARY_EXCLUDED_4", EXCL4),
            ("SUMMARY_NO_CTU13_6", NO_CTU6),
            ("SUMMARY_ALL_7", MAIN7),
        ]:
            valid_d = [d for d in sub_d if d in ds_means.index]
            if not valid_d:
                continue
            rec = dict(panel=p_name, dataset=f"mean_over_{len(valid_d)}_datasets", method=method, n_seeds=len(valid_d))
            for k in present_m:
                rec[f"{k}_mean"] = float(ds_means.loc[valid_d, k].mean())
                rec[f"{k}_sd"] = float(ds_means.loc[valid_d, k].std()) if len(valid_d) > 1 else 0.0
            panel_rows.append(rec)
    pd.DataFrame(panel_rows).to_csv(out_dir + "dev_vs_excluded_panels.csv", index=False)

    # 2. Operating point (online anchor tau) vs Retrospective nominal <=1% Stream-FPR ceiling diagnostic
    op_rows = []
    for (ds, m), g in df_main.groupby(["dataset", "method"]):
        row_op = dict(
            dataset=ds, method=m, n_seeds=len(g),
            online_threshold_source="anchor_holdout_benign_or_native_rule",
            online_FPR_mean=g["FPR"].mean(), online_FPR_sd=g["FPR"].std(),
            online_precision_mean=g["precision"].mean(), online_precision_sd=g["precision"].std(),
            online_recall_mean=g["recall"].mean(), online_recall_sd=g["recall"].std(),
            online_F1_mean=g["F1"].mean(), online_F1_sd=g["F1"].std(),
            online_macro_zd_mean=g["macro_zero_day_recall"].mean(), online_macro_zd_sd=g["macro_zero_day_recall"].std(),
            retrospective_threshold_source="posthoc_99pct_stream_benign_nominal_1pct_ceiling",
            retro_1fpr_precision_mean=g["precision_at1fpr"].mean(), retro_1fpr_precision_sd=g["precision_at1fpr"].std(),
            retro_1fpr_recall_mean=g["recall_at1fpr"].mean(), retro_1fpr_recall_sd=g["recall_at1fpr"].std(),
            retro_1fpr_macro_zd_mean=g["macro_zd_recall_at1fpr"].mean(), retro_1fpr_macro_zd_sd=g["macro_zd_recall_at1fpr"].std(),
        )
        for extra_col in (
            "realized_fpr_at1fpr", "ties_at_1fpr_thr", "tie_frac_at_1fpr_thr",
            "first_period_benign_fpr", "first_period_realized_fpr_at1fpr",
            "macro_first_period_benign_fpr", "macro_first_period_realized_fpr_at1fpr",
            "macro_zd_first_period_recall", "macro_zd_first_period_at1fpr",
        ):
            if extra_col in g.columns:
                row_op[f"{extra_col}_mean"] = g[extra_col].mean()
                row_op[f"{extra_col}_sd"] = g[extra_col].std()
        op_rows.append(row_op)
    pd.DataFrame(op_rows).to_csv(out_dir + "operating_vs_retrospective_1fpr.csv", index=False)

    # 3. Two-sided Wilcoxon + Holm + Friedman over complete comparator families (7 datasets, 6 CIC-merged, 6 excl-CTU13)
    stat_rows, eff_rows, eff_no_ctu_rows, ds_eff_rows = [], [], [], []
    rng = np.random.default_rng(2026)
    test_metrics = (
        "F1", "MCC", "AUROC",
        "macro_zero_day_recall", "macro_zd_recall_at1fpr",
        "macro_zd_first_period_recall", "macro_zd_first_period_at1fpr",
        "zd_recall_at1fpr", "pooled_zd_first_period_recall",
    )
    from scipy.stats import friedmanchisquare
    from inference import Q_NEMENYI
    for fam_tag, ours_list, comp_list in STAT_FAMILIES:
        for ref_ours in ours_list:
            if ref_ours not in df_main["method"].values:
                continue
            fam_methods = [ref_ours] + [m for m in comp_list if m in df_main["method"].values and m != ref_ours]
            if len(fam_methods) < 3:
                continue
            df_fam_sub = df_main[df_main["method"].isin(fam_methods)].copy()
            for met in test_metrics:
                if met not in df_fam_sub.columns:
                    continue
                t7, ranks7, meta7 = stats(df_fam_sub, ours=ref_ours, metric=met)
                ours_rk = float(ranks7[ref_ours]) if ref_ours in ranks7.index else np.nan
                for b_m in [m for m in fam_methods[1:] if m in t7.index]:
                    r = t7.loc[b_m]
                    stat_rows.append(dict(
                        comparison_family=fam_tag,
                        m_comparators=len(t7),
                        ours=ref_ours, baseline=b_m, metric=met, block_scheme="7_datasets",
                        n_blocks=int(r["n"]), mean_diff=float(r["mean_diff"]), wins=int(r["wins"]),
                        p_two_sided=float(r["p_two_sided"]), p_two_sided_holm=float(r["p_two_sided_holm"]),
                        p_one_sided_historical=float(r["p_one_sided"]),
                        p_one_sided_holm_historical=float(r["p_one_sided_holm"]),
                        ours_friedman_rank=ours_rk,
                        baseline_friedman_rank=float(ranks7[b_m]) if b_m in ranks7.index else np.nan,
                        nemenyi_CD=float(meta7["nemenyi_CD"]),
                        friedman_p=float(meta7["friedman_p"]),
                    ))
                for scheme_name, df_blk_src, grp_col in [
                    (
                        "6_testbed_blocks_CIC17_18_merged",
                        df_fam_sub.assign(unit6=df_fam_sub["dataset"].replace({"CIC17": "CIC_TESTBED", "CIC18": "CIC_TESTBED"})),
                        "unit6",
                    ),
                    (
                        "6_datasets_excl_CTU13",
                        df_fam_sub[df_fam_sub["dataset"] != "CTU13"].copy(),
                        "dataset",
                    ),
                ]:
                    piv6 = df_blk_src.groupby([grp_col, "method"])[met].mean().unstack("method")
                    if ref_ours in piv6.columns:
                        tmp_p = []
                        for b_m in [m for m in fam_methods[1:] if m in piv6.columns]:
                            sub = piv6[[ref_ours, b_m]].dropna()
                            if len(sub) < 2:
                                continue
                            d6 = (sub[ref_ours] - sub[b_m]).values
                            tmp_p.append((b_m, len(d6), float(d6.mean()), int((d6 > 0).sum()), signed_rank(d6, "two-sided")))
                        p_adj6 = holm([x[4] for x in tmp_p]) if tmp_p else []
                        piv6_clean = piv6[[c for c in fam_methods if c in piv6.columns]].dropna()
                        k6, n6_blk = piv6_clean.shape[1], len(piv6_clean)
                        fr6_p = (float(friedmanchisquare(*[piv6_clean[c].values for c in piv6_clean.columns]).pvalue)
                                 if n6_blk >= 3 and k6 >= 3 else np.nan)
                        cd6 = Q_NEMENYI.get(k6, np.nan) * np.sqrt(k6 * (k6 + 1) / (6 * n6_blk)) if n6_blk >= 3 else np.nan
                        rk6 = piv6_clean.rank(axis=1, ascending=False).mean() if n6_blk else pd.Series(dtype=float)
                        for (b_m, n6, md6, w6, p2_6), ph6 in zip(tmp_p, p_adj6):
                            stat_rows.append(dict(
                                comparison_family=fam_tag,
                                m_comparators=len(tmp_p),
                                ours=ref_ours, baseline=b_m, metric=met, block_scheme=scheme_name,
                                n_blocks=n6, mean_diff=md6, wins=w6,
                                p_two_sided=float(p2_6), p_two_sided_holm=float(ph6),
                                p_one_sided_historical=np.nan,
                                p_one_sided_holm_historical=np.nan,
                                ours_friedman_rank=float(rk6[ref_ours]) if ref_ours in rk6.index else np.nan,
                                baseline_friedman_rank=float(rk6[b_m]) if b_m in rk6.index else np.nan,
                                nemenyi_CD=float(cd6),
                                friedman_p=float(fr6_p),
                            ))

    # Pairwise effect sizes + 95% bootstrap CIs (7 datasets and 6 datasets excluding CTU-13)
    for ref_ours in ("ernp_K5A", "ernp_uncert_K5A", "ernp_F200_K5A", "ernp_B25_S200_K5A", "abl_evid_rep_K5A", "ernp_topal_K5A"):
        if ref_ours not in df_main["method"].values:
            continue
        for met in test_metrics:
            if met not in df_main.columns:
                continue
            piv7 = df_main.groupby(["dataset", "method"])[met].mean().unstack("method")
            if ref_ours in piv7.columns:
                for b_m in [c for c in piv7.columns if c != ref_ours]:
                    sub7 = piv7[[ref_ours, b_m]].dropna()
                    if len(sub7) >= 2:
                        dv = (sub7[ref_ours] - sub7[b_m]).values
                        boots = rng.choice(dv, size=(10000, len(dv)), replace=True).mean(axis=1)
                        lo, hi = np.quantile(boots, [0.025, 0.975])
                        eff_rows.append(dict(
                            ours=ref_ours, baseline=b_m, metric=met, n_datasets=len(dv),
                            mean_diff=float(dv.mean()), sd_diff=float(dv.std(ddof=1)),
                            ci95_lo=float(lo), ci95_hi=float(hi),
                        ))
                    sub6 = sub7.drop(index="CTU13", errors="ignore")
                    if len(sub6) >= 2:
                        dv6 = (sub6[ref_ours] - sub6[b_m]).values
                        boots6 = rng.choice(dv6, size=(10000, len(dv6)), replace=True).mean(axis=1)
                        lo6, hi6 = np.quantile(boots6, [0.025, 0.975])
                        eff_no_ctu_rows.append(dict(
                            ours=ref_ours, baseline=b_m, metric=met, n_datasets=len(dv6),
                            mean_diff=float(dv6.mean()), sd_diff=float(dv6.std(ddof=1)),
                            ci95_lo=float(lo6), ci95_hi=float(hi6),
                        ))
            if met in ("F1", "MCC", "macro_zero_day_recall", "macro_zd_first_period_recall"):
                for ds_name, g_ds in df_main.groupby("dataset"):
                    p_seed = g_ds.pivot_table(index="seed", columns="method", values=met)
                    if ref_ours not in p_seed.columns:
                        continue
                    for b_m in [c for c in p_seed.columns if c != ref_ours]:
                        sub_s = p_seed[[ref_ours, b_m]].dropna()
                        if len(sub_s) < 2:
                            continue
                        ds_v = (sub_s[ref_ours] - sub_s[b_m]).values
                        bs_s = rng.choice(ds_v, size=(10000, len(ds_v)), replace=True).mean(axis=1)
                        lo_s, hi_s = np.quantile(bs_s, [0.025, 0.975])
                        ds_eff_rows.append(dict(
                            resampling_scope="5_subsampled_seeds_within_dataset_not_independent_deployments",
                            dataset=ds_name, ours=ref_ours, baseline=b_m, metric=met, n_seeds=len(ds_v),
                            mean_diff=float(ds_v.mean()), sd_diff=float(ds_v.std(ddof=1)),
                            ci95_lo=float(lo_s), ci95_hi=float(hi_s),
                        ))
    pd.DataFrame(stat_rows).to_csv(out_dir + "statistical_tests_two_sided.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(out_dir + "paired_effect_sizes.csv", index=False)
    if eff_no_ctu_rows:
        pd.DataFrame(eff_no_ctu_rows).to_csv(out_dir + "paired_effect_sizes_no_ctu13.csv", index=False)
    if ds_eff_rows:
        pd.DataFrame(ds_eff_rows).to_csv(out_dir + "paired_effect_sizes_per_dataset.csv", index=False)


def build_per_family_and_retraction_tables(datasets, methods, seeds, out_dir):
    fam_rows = []
    for base in datasets:
        for s in seeds:
            sds = seeded_name(base, s)
            p_parq = common.STREAMS + f"{sds}.parquet"
            if not os.path.exists(p_parq):
                continue
            df = metric_labels(p_parq)
            anc = df.t.to_numpy() < common.anchor_end(sds, df.t.min())
            s_idx = np.flatnonzero(~anc)
            fam = df.fam.values[s_idx]
            known = set(df.fam.values[anc & (df.fam.values != "BENIGN")])
            days = common.stream_periods(df, s_idx, 24)
            fams_att = sorted(set(fam) - {"BENIGN"})
            for m in methods:
                nf = common.RESULTS + f"{sds}__{m}__s{s}.npz"
                if not os.path.exists(nf):
                    continue
                r = np.load(nf); fl, sc = r["flag"].astype(bool), r["score"]
                thr1 = float(np.quantile(sc[fam == "BENIGN"], 0.99)) if (fam == "BENIGN").any() else np.inf
                for z in fams_att:
                    zi = np.flatnonzero(fam == z)
                    first = zi[days[zi] == days[zi].min()]
                    fam_rows.append(dict(
                        dataset=base, method=m, seed=s, family=z,
                        is_unseen=(z not in known), n_stream_flows=int(len(zi)), n_first_period_flows=int(len(first)),
                        whole_stream_recall=float(fl[zi].mean()),
                        whole_stream_at1fpr=float((sc[zi] > thr1).mean()),
                        first_period_recall=float(fl[first].mean()),
                        first_period_at1fpr=float((sc[first] > thr1).mean()),
                    ))
    df_fam = pd.DataFrame(fam_rows)
    if len(df_fam):
        agg_f = df_fam.groupby(["dataset", "method", "family", "is_unseen"], as_index=False)[
            ["n_stream_flows", "whole_stream_recall", "whole_stream_at1fpr", "first_period_recall", "first_period_at1fpr"]
        ].agg(["mean", "std"]).reset_index()
        agg_f.columns = ["_".join(c).strip("_") for c in agg_f.columns]
        agg_f.to_csv(out_dir + "per_family_detection.csv", index=False)

    retr_methods = [
        "abl_prior_none_K5A", "abl_retr_none_K5A", "ernp_K5A", "rpl_prior_none_K5A", "rpl_retr_none_K5A",
        "abl_prior_none_B25_K5A", "abl_retr_none_B25_K5A", "ernp_B25_K5A", "rpl_prior_none_B25_K5A", "rpl_retr_none_B25_K5A",
    ]
    df_retr = collect(MAIN7, retr_methods, seeds)
    if len(df_retr):
        ben_apd, ben_dec, ben_flw = [], [], []
        stream_meta = {}
        for _, r_row in df_retr.iterrows():
            sds = r_row["stream"]; s_val = int(r_row["seed"]); m_val = r_row["method"]
            if sds not in stream_meta:
                df_s = metric_labels(common.STREAMS + f"{sds}.parquet")
                anc_s = df_s.t.to_numpy() < common.anchor_end(sds, df_s.t.min())
                si_s = np.flatnonzero(~anc_s)
                stream_meta[sds] = (df_s.fam.values[si_s] == "BENIGN", max(1, len(pd.unique(common.stream_periods(df_s, si_s, 24)))))
            ben_mask, n_days = stream_meta[sds]
            jf = common.RESULTS + f"{sds}__{m_val}__s{s_val}.json"
            nf = common.RESULTS + f"{sds}__{m_val}__s{s_val}.npz"
            au = json.load(open(jf, encoding="utf-8")).get("audit", []) if os.path.exists(jf) else []
            fl_r = np.load(nf)["flag"].astype(bool) if os.path.exists(nf) else np.zeros(len(ben_mask), bool)
            ben_apd.append(float((fl_r & ben_mask).sum()) / n_days)
            ben_dec.append(float(sum(int(a[1]) for a in au)) if au else np.nan)
            ben_flw.append(float(sum(int(a[2]) for a in au if int(a[1]))) if au else np.nan)
        df_retr = df_retr.assign(benign_alerts_per_day=ben_apd, benign_decisions=ben_dec, benign_confirmed_flows=ben_flw)
        agg_r = df_retr.groupby(["dataset", "method"], as_index=False)[
            ["F1", "MCC", "precision", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr",
             "benign_alerts_per_day", "benign_decisions", "benign_confirmed_flows", "labels"]
        ].agg(["mean", "std"]).reset_index()
        agg_r.columns = ["_".join(c).strip("_") for c in agg_r.columns]
        agg_r.to_csv(out_dir + "retraction_b25_b200.csv", index=False)
    return df_fam


def build_group_and_prob_audits(seeds, out_dir):
    grp_rows = []
    for base in MAIN7:
        for s in seeds:
            os.environ["EXP_SEED"] = str(s)
            sds = seeded_name(base, s)
            jf = common.RESULTS + f"{sds}__ernp_K5A__s{s}.json"
            if not os.path.exists(jf):
                continue
            info = json.load(open(jf, encoding="utf-8"))
            df, X, _, _, tr, _, s_idx, _ = common.load(sds)
            P0 = X[np.random.default_rng(s).choice(tr, min(40000, len(tr)), replace=False)]
            p0_uniq_frac = len(np.unique(P0, axis=0)) / max(1, len(P0))
            days = common.stream_periods(df, s_idx, 24)
            n_cal_days = len(pd.unique(days))
            aud = info.get("audit", [])
            act_days = len({str(a[0]) for a in aud})
            ben_g = [a for a in aud if int(a[1]) == 1]
            att_g = [a for a in aud if int(a[1]) == 0]
            sizes = np.array([int(a[2]) for a in aud], dtype=float) if aud else np.zeros(1)
            ben_sizes = np.array([int(a[2]) for a in ben_g], dtype=float) if ben_g else np.zeros(1)
            ben_rads = np.array([float(a[5]) for a in ben_g], dtype=float) if ben_g else np.zeros(1)
            nf_p = common.RESULTS + f"{sds}__ernp_K5A__s{s}.npz"
            fl_s = np.load(nf_p)["flag"].astype(bool) if os.path.exists(nf_p) else None
            per_al_counts = [int(fl_s[days == d].sum()) for d in pd.unique(days)] if fl_s is not None else []
            single_skip = info.get("single_alert_periods_skipped")
            if single_skip is None:
                single_skip = sum(int(c == 1) for c in per_al_counts)
            zero_al_p = sum(int(c == 0) for c in per_al_counts)
            sub_b_p = sum(int(2 <= c < 200) for c in per_al_counts)
            grp_rows.append(dict(
                dataset=base, seed=s, eps=float(info["eps"]), p0_unique_frac=float(p0_uniq_frac),
                calendar_dates=n_cal_days, active_decision_days=act_days,
                zero_alert_periods=int(zero_al_p),
                single_alert_periods_skipped=int(single_skip),
                fewer_than_B_alert_periods=int(sub_b_p),
                total_decisions=int(info["labels_used"]),
                decisions_per_calendar_date=info["labels_used"] / max(1, n_cal_days),
                decisions_per_active_day=info["labels_used"] / max(1, act_days),
                group_size_median=float(np.median(sizes)),
                group_size_iqr=float(np.quantile(sizes, 0.75) - np.quantile(sizes, 0.25)),
                group_size_p90=float(np.quantile(sizes, 0.90)),
                group_size_max=int(np.max(sizes)),
                benign_groups=len(ben_g),
                attack_groups=len(att_g),
                singleton_benign_group_pct=100.0 * float((ben_sizes == 1).mean()) if len(ben_g) else 0.0,
                multiflow_zero_rad_benign_group_pct=100.0 * float(((ben_sizes > 1) & (ben_rads <= 1e-6)).mean()) if len(ben_g) else 0.0,
                impure_benign_group_pct=100.0 * float(np.mean([int(a[3]) > 0 for a in ben_g])) if len(ben_g) else 0.0,
                benign_group_attack_flow_pct=100.0 * sum(int(a[3]) for a in ben_g) / max(1, sum(int(a[2]) for a in ben_g)),
                impure_attack_group_pct=100.0 * float(np.mean([int(a[3]) > 0 for a in att_g])) if len(att_g) else 0.0,
                attack_group_benign_flow_pct=100.0 * sum(int(a[3]) for a in att_g) / max(1, sum(int(a[2]) for a in att_g)),
                incorrect_propagated_labels=int(sum(int(a[3]) for a in aud)),
            ))
    df_grp = pd.DataFrame(grp_rows)
    if len(df_grp):
        df_grp.groupby("dataset", as_index=False).mean(numeric_only=True).to_csv(
            out_dir + "group_purity_and_eps_audit.csv", index=False
        )
    if os.path.exists(common.STREAMS + "CIC18.parquet"):
        df18 = pd.read_parquet(common.STREAMS + "CIC18.parquet", columns=["t", "fam"])
        anc18 = df18["t"].values < common.anchor_end("CIC18", df18["t"].min())
        anc_dates = sorted(pd.to_datetime(df18["t"].values[anc18], unit="s").strftime("%Y-%m-%d").unique())
        str_dates = sorted(pd.to_datetime(df18["t"].values[~anc18], unit="s").strftime("%Y-%m-%d").unique())
        with open(out_dir + "cic18_day_count_audit.json", "w", encoding="utf-8") as f18:
            json.dump(dict(
                anchor_utc_dates=anc_dates, n_anchor_utc_dates=len(anc_dates),
                stream_utc_dates=str_dates, n_stream_utc_dates=len(str_dates),
                explanation="Capture sessions in New Brunswick (UTC-4) cross 00:00 UTC, yielding 8 post-anchor UTC calendar dates.",
            ), f18, indent=2)

    prob_rows = []
    inj_bases = ["CIDDS_ctx_injvalidinit_bf", "CIDDS_ctx_injvalidresp_bf"]
    base_ms = [
        "ernp_K5A", "ernp_F200_K5A", "ernp_B25_S200_K5A", "abl_evid_rep_K5A", "ernp_topal_K5A",
        "abl_retr_none_K5A", "abl_prior_none_K5A", "abl_self_K5A", "ernp_B0_K5A",
        "ernp_uncert_K5A", "gbm_al_uncert", "ssf_causal_mm", "ssf_causal",
        "gmm_ben_grp", "kde_ben_grp", "slad_ben_grp",
    ]
    all_pm = [m + sfx for m in base_ms for sfx in ("", "_R50", "_R100", "_PLin", "_PLog")]
    df_p = collect(inj_bases, all_pm, seeds)
    if len(df_p):
        for _, row in df_p.iterrows():
            jf = common.RESULTS + f"{row['stream']}__{row['method']}__s{int(row['seed'])}.json"
            inf = json.load(open(jf, encoding="utf-8")) if os.path.exists(jf) else {}
            prob_rows.append(dict(
                dataset=row["dataset"], method=row["method"], seed=int(row["seed"]),
                payload_recall=row.get("payload_recall", np.nan),
                FPR=row["FPR"], absorption_day=row.get("absorption_day", np.nan),
                prob_ramp_mode=inf.get("prob_ramp_mode", "deterministic"),
                prob_ramp_queries=inf.get("prob_ramp_queries", 0),
                prob_ramp_detected=inf.get("prob_ramp_detected", 0),
                actual_ramp_detect_rate=inf.get("actual_ramp_detect_rate", np.nan),
            ))
        pd.DataFrame(prob_rows).groupby(["dataset", "method"], as_index=False).mean(numeric_only=True).to_csv(
            out_dir + "probabilistic_analyst_audit.csv", index=False
        )


def build_four_region_distance_audit(seeds, out_dir):
    """Post-hoc pre-period distance diagnostic across seeds (RQ4).
    For each day i >= 1 (Day 0 has E_0 = empty and zero retraction effect), stream flows of day i are partitioned by
    distance d(x, E_{i-1}) to benign groups confirmed STRICTLY BEFORE day i:
      Region 0: d <= 1e-6 (exact duplicates of previously confirmed benign evidence E_{i-1})
      Region 1: 1e-6 < d <= eps (non-duplicate retraction neighbourhood)
      Region 2: eps < d <= 3*eps (Gaussian tail transition)
      Region 3: d > 3*eps (outside retraction footprint)
    Separately measures: (i) prior mass reduction 1 - r_{i-1}(x), (ii) operating alert rate (FPR / recall) with vs
    without retraction, and (iii) fitted classifier score shift s_ERNP - s_no_retr."""
    seed_rows = []
    for base in MAIN7:
        for s in seeds:
            os.environ["EXP_SEED"] = str(s)
            ds = seeded_name(base, s)
            jf = common.RESULTS + f"{ds}__ernp_K5A__s{s}.json"
            nf_full = common.RESULTS + f"{ds}__ernp_K5A__s{s}.npz"
            nf_noretr = common.RESULTS + f"{ds}__rpl_retr_none_K5A__s{s}.npz"
            noretr_src = "rpl_retr_none_K5A"
            if not os.path.exists(nf_noretr):
                nf_noretr = common.RESULTS + f"{ds}__abl_retr_none_K5A__s{s}.npz"
                noretr_src = "abl_retr_none_K5A"
            if not (os.path.exists(jf) and os.path.exists(nf_full) and os.path.exists(nf_noretr)):
                continue
            info = json.load(open(jf, encoding="utf-8"))
            eps = float(info["eps"])
            df, X, _, _, _, _, s_idx, anc = common.load(ds)
            fam_all = df["fam"].values
            fam = fam_all[s_idx]
            known = set(fam_all[anc & (fam_all != "BENIGN")])
            day = common.stream_periods(df, s_idx, 24)
            order = list(dict.fromkeys(day))

            r_full = np.load(nf_full); s_full, fl_full = r_full["score"], r_full["flag"].astype(bool)
            r_nr = np.load(nf_noretr); s_nr, fl_nr = r_nr["score"], r_nr["flag"].astype(bool)
            rng_s = np.random.default_rng(1000 + s)

            # Reconstruct benign groups confirmed at the end of each day d
            conf_by_day = {}
            n_dec_replayed = 0
            for d in order:
                idx = np.where(day == d)[0]
                al = s_idx[idx][fl_full[idx]]
                if len(al) < 2:
                    conf_by_day[d] = None
                    continue
                k = min(200, len(al))
                km = MiniBatchKMeans(k, random_state=s, n_init=3).fit(X[al])
                day_ben = []
                for cl in range(k):
                    mem = al[km.labels_ == cl]
                    if not len(mem):
                        continue
                    rep = mem[np.argmin(np.linalg.norm(X[mem] - km.cluster_centers_[cl], axis=1))]
                    n_dec_replayed += 1
                    if fam_all[rep] == "BENIGN":
                        day_ben.append(X[mem])
                conf_by_day[d] = np.vstack(day_ben) if day_ben else None

            # Accumulate causal E_{i-1} across days i >= 1
            acc = {
                (rname, ctag): dict(n=0, pmr=[], shf=[], fl_f=0, fl_n=0)
                for rname in ("d_eq_0_exact_dup", "0_lt_d_le_eps_nondup_neigh", "eps_lt_d_le_3eps_tail", "d_gt_3eps_outside")
                for ctag in ("benign", "zero_day_attack")
            }
            tot_cls = {"benign": 0, "zero_day_attack": 0}
            prev_blocks = []
            for i, d in enumerate(order):
                if i > 0 and conf_by_day[order[i - 1]] is not None:
                    prev_blocks.append(conf_by_day[order[i - 1]])
                if i == 0 or not prev_blocks:
                    continue
                E_prev = np.vstack(prev_blocks)
                nn_prev = NearestNeighbors(n_neighbors=1).fit(E_prev)

                idx = np.where(day == d)[0]
                ben_loc = idx[fam[idx] == "BENIGN"]
                zd_loc = idx[(fam[idx] != "BENIGN") & ~np.isin(fam[idx], list(known))]
                if len(ben_loc) > 15000:
                    ben_loc = np.sort(rng_s.choice(ben_loc, 15000, replace=False))
                if len(zd_loc) > 15000:
                    zd_loc = np.sort(rng_s.choice(zd_loc, 15000, replace=False))
                q_loc = np.r_[ben_loc, zd_loc]
                if not len(q_loc):
                    continue
                is_zd = np.r_[np.zeros(len(ben_loc), bool), np.ones(len(zd_loc), bool)]
                tot_cls["benign"] += len(ben_loc)
                tot_cls["zero_day_attack"] += len(zd_loc)

                dists = nn_prev.kneighbors(X[s_idx[q_loc]])[0][:, 0]
                pmr = np.exp(-(dists ** 2) / (2.0 * eps * eps))
                # Clip unbounded pure-leaf GBDT log-odds to [-20, 20] (prob within 2e-9 of 0/1) so Hessian spikes
                # (+4735 vs +57457 when both P=1.0) do not distort the mean score shift
                shf = np.clip(s_full[q_loc], -20.0, 20.0) - np.clip(s_nr[q_loc], -20.0, 20.0)

                rmasks = [
                    ("d_eq_0_exact_dup", dists <= 1e-6),
                    ("0_lt_d_le_eps_nondup_neigh", (dists > 1e-6) & (dists <= eps)),
                    ("eps_lt_d_le_3eps_tail", (dists > eps) & (dists <= 3.0 * eps)),
                    ("d_gt_3eps_outside", dists > 3.0 * eps),
                ]
                for rname, rmask in rmasks:
                    for ctag, cmask in [("benign", ~is_zd), ("zero_day_attack", is_zd)]:
                        m = rmask & cmask
                        if not m.any():
                            continue
                        bucket = acc[(rname, ctag)]
                        bucket["n"] += int(m.sum())
                        bucket["pmr"].append(pmr[m])
                        bucket["shf"].append(shf[m])
                        bucket["fl_f"] += int(fl_full[q_loc[m]].sum())
                        bucket["fl_n"] += int(fl_nr[q_loc[m]].sum())

            et_final = np.vstack(prev_blocks + ([conf_by_day[order[-1]]] if order and conf_by_day[order[-1]] is not None else [])) if (prev_blocks or (order and conf_by_day[order[-1]] is not None)) else np.zeros((0, X.shape[1]))
            et_uniq = len(np.unique(et_final, axis=0)) if len(et_final) else 0
            for (rname, ctag), bucket in acc.items():
                n_b = bucket["n"]
                pmr_all = np.concatenate(bucket["pmr"]) if n_b else np.zeros(0)
                shf_all = np.concatenate(bucket["shf"]) if n_b else np.zeros(0)
                seed_rows.append(dict(
                    dataset=base, seed=s, no_retr_source=noretr_src, eps=eps,
                    replayed_decisions=n_dec_replayed, logged_decisions=int(info["labels_used"]),
                    et_final_rows=int(len(et_final)), et_final_unique_rows=int(et_uniq),
                    region=rname, traffic_class=ctag, n_flows=n_b,
                    share_of_class_pct=100.0 * float(n_b / max(1, tot_cls[ctag])),
                    mean_prior_mass_reduction=(float(pmr_all.mean()) if n_b else np.nan),
                    alert_rate_ernp=(float(bucket["fl_f"] / n_b) if n_b else np.nan),
                    alert_rate_no_retr=(float(bucket["fl_n"] / n_b) if n_b else np.nan),
                    mean_fitted_score_shift=(float(shf_all.mean()) if n_b else np.nan),
                    median_fitted_score_shift=(float(np.median(shf_all)) if n_b else np.nan),
                ))
    df_dist = pd.DataFrame(seed_rows)
    if len(df_dist):
        df_dist.to_csv(out_dir + "retraction_distance_regions_runs.csv", index=False)
        agg_cols = [
            "eps", "et_final_rows", "et_final_unique_rows", "n_flows", "share_of_class_pct",
            "mean_prior_mass_reduction", "alert_rate_ernp", "alert_rate_no_retr",
            "mean_fitted_score_shift", "median_fitted_score_shift",
        ]
        agg = df_dist.groupby(["dataset", "region", "traffic_class"], as_index=False)[agg_cols].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        agg.to_csv(out_dir + "retraction_distance_regions.csv", index=False)


def build_ctu13_verified_normal_audit(methods, seeds, out_dir):
    """Separate evaluation on CTU-13 verified 'normal' flows vs unverified 'background' flows (RQ5)."""
    rows = []
    for s in seeds:
        sds = seeded_name("CTU13", s)
        p_parq = common.STREAMS + f"{sds}.parquet"
        if not os.path.exists(p_parq):
            continue
        df = pd.read_parquet(p_parq, columns=["t", "fam", "lab"])
        anc = df["t"].values < common.anchor_end(sds, df["t"].min())
        s_idx = np.flatnonzero(~anc)
        lab = df["lab"].values[s_idx]
        m_norm = lab == "normal"
        m_bg = lab == "background"
        m_bot = lab == "botnet"
        m_ver = m_norm | m_bot
        y_ver = m_bot[m_ver]
        for m in methods:
            nf = common.RESULTS + f"{sds}__{m}__s{s}.npz"
            if not os.path.exists(nf):
                continue
            r = np.load(nf); fl, sc = r["flag"].astype(bool), r["score"]
            tp = int((fl & m_bot).sum()); fn = int((~fl & m_bot).sum())
            fp_n = int((fl & m_norm).sum()); tn_n = int((~fl & m_norm).sum())
            prec_n = tp / max(1, tp + fp_n); rec_b = tp / max(1, tp + fn)
            f1_n = 2 * prec_n * rec_b / max(1e-9, prec_n + rec_b)
            auc_n = float(roc_auc_score(y_ver, sc[m_ver])) if len(np.unique(y_ver)) > 1 else np.nan
            rows.append(dict(
                dataset="CTU13", method=m, seed=s,
                n_verified_normal=int(m_norm.sum()), n_unverified_background=int(m_bg.sum()), n_botnet=int(m_bot.sum()),
                FPR_verified_normal=float(fl[m_norm].mean()) if m_norm.any() else np.nan,
                FPR_unverified_background=float(fl[m_bg].mean()) if m_bg.any() else np.nan,
                FPR_combined_assumed_benign=float(fl[m_norm | m_bg].mean()),
                F1_verified_normal_vs_botnet=float(f1_n),
                AUROC_verified_normal_vs_botnet=auc_n,
            ))
    df_ctu = pd.DataFrame(rows)
    if len(df_ctu):
        agg = df_ctu.groupby(["dataset", "method"], as_index=False)[
            ["n_verified_normal", "n_unverified_background", "FPR_verified_normal", "FPR_unverified_background",
             "FPR_combined_assumed_benign", "F1_verified_normal_vs_botnet", "AUROC_verified_normal_vs_botnet"]
        ].agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        agg.to_csv(out_dir + "ctu13_verified_normal_audit.csv", index=False)
    return df_ctu


def build_remaining_revision_tables(headline_methods, df_fam, seeds, out_dir):
    """Exports complete CSV tables for protocol realism / SIMARGL_all, 6-parameter sensitivity,
    rapid-drift & mechanism checks, RQ2 poisoning/camouflage, and 5-seed secondary tables."""
    key_m = ["F1", "MCC", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr", "macro_zd_first_period_recall", "labels"]

    # 1. Realism streams & SIMARGL_all overall summary (RQ5)
    real_dss = ["CIC17", "CIC17_startctx", "CIC17_compctx", "CIC17_unif", "SIMARGL", "SIMARGL_all"]
    df_real = collect(real_dss, headline_methods, seeds)
    if len(df_real):
        # Fixed-8-family macro recall on CIC17_unif (counting absent rare unseen families as 0 vs NaN)
        if df_fam is not None and not df_fam.empty and (df_fam.dataset == "CIC17").any():
            all_cic17_unseen = sorted(df_fam[(df_fam.dataset == "CIC17") & df_fam.is_unseen]["family"].unique())
            if all_cic17_unseen:
                f8_map = {}
                sub_u = df_fam[(df_fam.dataset == "CIC17_unif") & df_fam.is_unseen]
                for (m, s), grp in sub_u.groupby(["method", "seed"]):
                    rec_d = dict(zip(grp["family"], grp["whole_stream_recall"]))
                    f8_map[(m, int(s))] = float(np.mean([rec_d.get(z, 0.0) for z in all_cic17_unseen]))
                df_real["fixed_all8_macro_zd_recall"] = [
                    f8_map.get((r["method"], int(r["seed"])), np.nan) if r["dataset"] == "CIC17_unif" else np.nan
                    for _, r in df_real.iterrows()
                ]
        cols_r = [c for c in key_m + ["fixed_all8_macro_zd_recall"] if c in df_real.columns]
        agg_real = df_real.groupby(["dataset", "method"], as_index=False)[cols_r].agg(["mean", "std"]).reset_index()
        agg_real.columns = ["_".join(c).strip("_") for c in agg_real.columns]
        agg_real.to_csv(out_dir + "realism_and_simargl_summary.csv", index=False)

    # 2. Full 6-parameter sensitivity + classifier & prior/retraction ablations across 7 datasets x 5 seeds (RQ4/RQ5)
    sens_methods = [
        "ernp_K5A", "ernp_K5",
        "sens_rho0.1_K5A", "sens_rho0.2_K5A", "sens_rho0.5_K5A",
        "sens_K1_A", "sens_K2_A", "sens_K3_A", "sens_K10_A",
        "sens_mass0.25_K5A", "sens_mass0.5_K5A", "sens_mass2_K5A",
        "sens_eps0.5_K5A", "sens_eps2_K5A",
        "ernp_F002_K5A", "sens_fpr0.005_K5A", "sens_fpr0.02_K5A", "sens_rule_post_K5A",
        "sens_drop0_K5A", "sens_drop1e4_K5A", "sens_drop1e2_K5A",
        "sens_clf_rf_A", "sens_clf_mlp_A",
        "ernp_B0_K5A", "abl_evid_rep_K5A", "abl_retr_none_K5A", "abl_retr_hard_K5A",
        "abl_prior_none_K5A", "abl_prior_scarf_K5A", "abl_prior_uniform_K5A", "abl_prior_marginal_K5A",
        "abl_feat_flow_K5A", "abl_self_K5A",
    ]
    df_sens = collect(MAIN7, sens_methods, seeds)
    if len(df_sens):
        piv_f1 = df_sens.pivot_table(index=["dataset", "seed"], columns="method", values="F1")
        piv_mcc = df_sens.pivot_table(index=["dataset", "seed"], columns="method", values="MCC")
        if "ernp_K5A" in piv_f1.columns:
            df_sens["delta_F1_vs_K5A"] = [
                r["F1"] - piv_f1.loc[(r["dataset"], r["seed"]), "ernp_K5A"]
                if (r["dataset"], r["seed"]) in piv_f1.index and pd.notna(piv_f1.loc[(r["dataset"], r["seed"]), "ernp_K5A"]) else np.nan
                for _, r in df_sens.iterrows()
            ]
            df_sens["delta_MCC_vs_K5A"] = [
                r["MCC"] - piv_mcc.loc[(r["dataset"], r["seed"]), "ernp_K5A"]
                if (r["dataset"], r["seed"]) in piv_mcc.index and pd.notna(piv_mcc.loc[(r["dataset"], r["seed"]), "ernp_K5A"]) else np.nan
                for _, r in df_sens.iterrows()
            ]
        scols = [c for c in key_m + ["delta_F1_vs_K5A", "delta_MCC_vs_K5A"] if c in df_sens.columns]
        agg_sens = df_sens.groupby(["dataset", "method"], as_index=False)[scols].agg(["mean", "std"]).reset_index()
        agg_sens.columns = ["_".join(c).strip("_") for c in agg_sens.columns]
        agg_sens.to_csv(out_dir + "hyperparameter_sensitivity_6params.csv", index=False)

        # Explicit two-sided Wilcoxon + Holm + exact unrounded sign audit for Table 9 ablations (RQ4)
        abl_list = [
            "ernp_B0_K5A", "abl_evid_rep_K5A", "abl_retr_none_K5A", "abl_retr_hard_K5A",
            "abl_prior_scarf_K5A", "abl_prior_uniform_K5A", "abl_prior_marginal_K5A", "abl_prior_none_K5A",
            "abl_feat_flow_K5A", "abl_self_K5A", "ernp_K5",
        ]
        rng_a = np.random.default_rng(2026)
        abl_stat_rows = []
        for met in ("F1", "MCC", "macro_zero_day_recall"):
            if met not in df_sens.columns:
                continue
            dm = df_sens.groupby(["dataset", "method"])[met].mean().unstack("method")
            if "ernp_K5A" not in dm.columns:
                continue
            raw_items = []
            for ab in abl_list:
                if ab not in dm.columns:
                    continue
                sub = dm[[ab, "ernp_K5A"]].dropna()
                if len(sub) < 2:
                    continue
                d_ab = (sub[ab] - sub["ernp_K5A"]).values  # negative = ablation worse than ERNP
                p2 = signed_rank(-d_ab, "two-sided")
                p1 = signed_rank(-d_ab, "greater")
                raw_items.append((ab, sub.index.tolist(), d_ab, p2, p1))
            ab5_set = {"ernp_B0_K5A", "abl_evid_rep_K5A", "abl_retr_none_K5A", "abl_prior_scarf_K5A", "abl_prior_none_K5A"}
            raw_ab5 = [x for x in raw_items if x[0] in ab5_set]
            h5_2 = dict(zip([x[0] for x in raw_ab5], holm([x[3] for x in raw_ab5]))) if raw_ab5 else {}
            h5_1 = dict(zip([x[0] for x in raw_ab5], holm([x[4] for x in raw_ab5]))) if raw_ab5 else {}
            p2_h = holm([x[3] for x in raw_items]) if raw_items else []
            p1_h = holm([x[4] for x in raw_items]) if raw_items else []
            for (ab, dnames, d_ab, p2, p1), ph2, ph1 in zip(raw_items, p2_h, p1_h):
                bs = rng_a.choice(d_ab, size=(10000, len(d_ab)), replace=True).mean(axis=1)
                lo, hi = np.quantile(bs, [0.025, 0.975])
                abl_stat_rows.append(dict(
                    ablation=ab, metric=met, n_datasets=len(d_ab),
                    mean_delta_vs_ERNP=float(d_ab.mean()),
                    ci95_lo=float(lo), ci95_hi=float(hi),
                    worse_unrounded_count=int((d_ab < 0).sum()),
                    worse_rounded_3dec_count=int((np.round(d_ab, 3) < 0).sum()),
                    min_abs_delta_dataset=dnames[int(np.argmin(np.abs(d_ab)))],
                    min_abs_delta_unrounded=float(d_ab[int(np.argmin(np.abs(d_ab)))]),
                    p_two_sided=p2,
                    p_two_sided_holm5=h5_2.get(ab, np.nan),
                    p_two_sided_holm_all=float(ph2),
                    p_one_sided_historical=p1,
                    p_one_sided_holm5_historical=h5_1.get(ab, np.nan),
                    p_one_sided_holm_all_historical=float(ph1),
                ))
        if abl_stat_rows:
            pd.DataFrame(abl_stat_rows).to_csv(out_dir + "ablation_tests_two_sided.csv", index=False)

    # 3. Rapid benign drift mitigations & duplicate/singleton/analytic checks (RQ4/RQ5)
    drift_mech_methods = [
        "ernp_K5A", "ernp_epsdrift_K5A", "ernp_shaped_K5A", "ernp_local_K5A",
        "ernp_win10k_K5A", "ernp_surge_K5A", "ernp_P4_K5A", "ernp_P1_K5A",
        "ernp_analytic_K5A", "ernp_dedup_K5A", "ernp_noexact_K5A", "ernp_min1_K5A", "ernp_benonly_K5A",
    ]
    df_dm = collect(MAIN7, drift_mech_methods, seeds)
    if len(df_dm):
        agg_dm = df_dm.groupby(["dataset", "method"], as_index=False)[key_m].agg(["mean", "std"]).reset_index()
        agg_dm.columns = ["_".join(c).strip("_") for c in agg_dm.columns]
        agg_dm.to_csv(out_dir + "rapid_drift_and_mechanism_checks.csv", index=False)

    # 4. RQ2 Poisoning & Camouflage across baselines & ERNP controls
    rq2_dss = [
        "CIDDS_ctx_injinit", "CIDDS_ctx_injresp", "CIDDS_ctx_injinit_bf", "CIDDS_ctx_injresp_bf",
        "CIDDS_ctx_injvalidinit_bf", "CIDDS_ctx_injvalidresp_bf",
        "CIDDS_ctx_injcamo1_bf", "CIDDS_ctx_injcamo3_bf",
    ]
    rq2_ms = [
        "ernp_K5A", "ernp_F200_K5A", "ernp_B25_S200_K5A", "abl_evid_rep_K5A", "ernp_topal_K5A",
        "ernp_uncert_K5A", "gbm_al_uncert", "abl_retr_none_K5A", "abl_prior_none_K5A",
        "ernp_B0_K5A", "abl_self_K5A",
        "ssf_causal_mm", "ssf_causal_mm_B25", "ssf_causal", "memstream_rnd", "memstream",
        "owad_lr3", "owad", "cade_t1", "cade", "trident_t1", "trident",
        "gmm_ben_grp", "kde_ben_grp", "slad", "slad_ben_grp",
    ]
    df_rq2 = collect(rq2_dss, rq2_ms, seeds)
    if len(df_rq2):
        pcols = [c for c in ["payload_recall", "rec::INJ_camo", "rec::INJ_ramp", "FPR", "F1", "MCC", "AUROC", "absorption_day", "labels"] if c in df_rq2.columns]
        agg_rq2 = df_rq2.groupby(["dataset", "method"], as_index=False)[pcols].agg(["mean", "std"]).reset_index()
        agg_rq2.columns = ["_".join(c).strip("_") for c in agg_rq2.columns]
        agg_rq2.to_csv(out_dir + "poisoning_and_camouflage_summary.csv", index=False)

    # 5. Completed 5-seed secondary tables: CIC17_full, CIC18_x10, RQ3 budget, RQ5 noise/delay/cadence
    sec_rows = []
    df_scale = collect(["CIC17_full", "CIC18_x10"], headline_methods, seeds)
    if len(df_scale):
        sec_rows.append(df_scale.assign(study="scale_full_and_x10"))
    bud_ms = [f"{m}_B{B}" + ("_K5A" if m == "ernp" else "") for B in (25, 50, 100, 400) for m in ("ernp", "ssf_causal_mm", "ssf_causal", "owad_lr3", "owad")]
    df_bud = collect(["ToN_ctx", "CIC18"], bud_ms, seeds)
    if len(df_bud):
        sec_rows.append(df_bud.assign(study="rq3_budget_sweep_5seeds"))
    noi_ms = ["ernp_N5_K5A", "ernp_N10_K5A", "ernp_N20_K5A", "ssf_causal_mm_N10", "ssf_causal_N10", "owad_lr3_N10", "owad_N10"]
    df_noi = collect(["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18"], noi_ms, seeds)
    if len(df_noi):
        sec_rows.append(df_noi.assign(study="rq5_label_noise_5seeds"))
    del_ms = [
        "ernp_D1_K5A", "ernp_D2_K5A", "ssf_causal_mm_D1", "ssf_causal_mm_D2", "ssf_causal_D1",
        "owad_lr3_D1", "owad_lr3_D2", "owad_D1", "ssf_causal_mm_P4", "owad_lr3_P4", "ernp_P4_K5A",
    ]
    df_del = collect(MAIN7, del_ms, seeds)
    if len(df_del):
        sec_rows.append(df_del.assign(study="rq5_delay_and_cadence_5seeds"))
    if sec_rows:
        df_sec = pd.concat(sec_rows, ignore_index=True)
        agg_sec = df_sec.groupby(["study", "dataset", "method"], as_index=False)[
            [c for c in key_m + ["AUPRC"] if c in df_sec.columns]
        ].agg(["mean", "std", "count"]).reset_index()
        agg_sec.columns = ["_".join(c).strip("_") for c in agg_sec.columns]
        agg_sec.to_csv(out_dir + "completed_5seed_secondary_tables.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-distance", action="store_true")
    args = ap.parse_args()

    out_dir = common.ROOT + "exp/reports/access_rev/"
    os.makedirs(out_dir, exist_ok=True)

    headline_methods = [
        "ernp_K5A", "ernp_F200_K5A", "ernp_B25_S200_K5A", "abl_evid_rep_K5A", "ernp_topal_K5A",
        "ernp_uncert_K5A", "gbm_al_uncert", "ernp_benonly_K5A",
        "abl_prior_none_K5A", "abl_retr_none_K5A",
        "ssf_causal_mm", "ssf_causal", "ssf_causal_mm_W20000", "ssf_causal_mm_W20000_Bday", "ssf_causal_W20000",
        "ssf_causal_mm_G", "ssf_causal_G",
        "owad_lr3", "owad_lr4", "owad",
        "memstream_rnd", "memstream_rnd_q50", "memstream_rnd_q90", "memstream", "memstream_fn",
        "cade_t1", "cade", "trident_t1", "trident", "trident_adapt",
        "gmm_ben_grp", "gmm_ben_flow", "gmm_static", "kde_ben_grp", "kde_ben_flow", "kde_static",
        "slad", "slad_ben_grp", "slad_ben_flow",
        "knn", "iforest", "ae_static",
    ]
    print("1/7 Collecting main dataset metrics ...", flush=True)
    df_main = collect(MAIN7, headline_methods, args.seeds)
    if len(df_main):
        df_main.to_csv(out_dir + "baseline_before_after_runs.csv", index=False)
        agg_ba = df_main.groupby(["dataset", "method"], as_index=False)[
            ["F1", "MCC", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr",
             "macro_zd_first_period_recall", "macro_zd_first_period_at1fpr", "labels"]
        ].agg(["mean", "std", "count"]).reset_index()
        agg_ba.columns = ["_".join(c).strip("_") for c in agg_ba.columns]
        agg_ba.to_csv(out_dir + "baseline_before_after.csv", index=False)

    print("2/7 Building 7-field label accounting & CTU-13 verified-normal audits ...", flush=True)
    build_label_accounting(MAIN7 + ["SIMARGL_all"], headline_methods, args.seeds, out_dir)
    build_ctu13_verified_normal_audit(headline_methods, args.seeds, out_dir)

    print("3/7 Building Dev vs Excluded panels, 1% FPR comparison, two-sided stats & CIs ...", flush=True)
    build_panels_and_stats(df_main, out_dir)

    print("4/7 Running shared offline early time-slice calibration ...", flush=True)
    build_early_slice_calibration(MAIN7, args.seeds, out_dir)

    print("5/7 Building per-family recall, B=25/B=200 retraction, group & probabilistic analyst audits ...", flush=True)
    df_fam = build_per_family_and_retraction_tables(
        MAIN7 + ["CIC17_compctx", "CIC17_startctx", "CIC17_unif", "SIMARGL_all"], headline_methods, args.seeds, out_dir
    )
    build_group_and_prob_audits(args.seeds, out_dir)

    print("6/7 Exporting realism, 6-param sensitivity, rapid-drift, RQ2 poisoning & 5-seed secondary tables ...", flush=True)
    build_remaining_revision_tables(headline_methods, df_fam, args.seeds, out_dir)

    if not args.skip_distance:
        print("7/7 Running causal E_{t-1} 4-region retraction distance & duplicate audit ...", flush=True)
        build_four_region_distance_audit(args.seeds, out_dir)

    print(f"ALL REVISION REPORTS WRITTEN TO {out_dir}", flush=True)


if __name__ == "__main__":
    main()
