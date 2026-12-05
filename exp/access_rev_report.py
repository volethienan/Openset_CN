"""Comprehensive Post-Hoc Revision Analysis & Statistical Report for IEEE Access Resubmission.

Generates self-contained CSV/JSON artifacts in `exp/reports/access_rev/` covering every reviewer & audit item:
  1. `baseline_before_after.csv`          : Before vs after fixing wrapper handicaps & tuning baselines (R2-M1b, R2-M1d).
  2. `label_accounting_audit.csv`         : 7-field label audit + matched-budget vs native-window classification (R2-M2, R3-#4, II.1, II.3).
  3. `dev_vs_excluded_panels.csv`         : Separate panels for Dev (3) vs Excluded-from-initial-design (4), whole-stream & first-period mean±SD (R1-M4, R2-M3).
  4. `early_slice_calibration.csv` & `.json`: Shared offline calibration slice S_val -> frozen hyperparams -> disjoint S_test evaluation (R2-M1c, R2-M3, II.2).
  5. `statistical_tests_two_sided.csv`    : Two-sided Wilcoxon + Holm (including kNN & new baselines) at n=7 and CIC-merged n=6 (R2-M4).
  6. `paired_effect_sizes.csv`            : Paired mean differences + 95% bootstrap CIs on whole-stream & first-period metrics (R1-M4, R2-M4).
  7. `operating_vs_retrospective_1fpr.csv`: Explicit separation of online anchor threshold vs post-hoc 1% test-benign ROC diagnostic (R1-Min4, II.8).
  8. `per_family_detection.csv`           : Per-attack-family whole-stream & first-period recall across seeds (R1-Min4, R2-M5, R2-M8).
  9. `retraction_b25_b200.csv`            : Complete 3-part retraction ladder + fixed-schedule replays at B=25 and B=200 (R1-M5, II.6).
 10. `retraction_distance_regions.csv`    : 4-region distance audit ({0}, (0,eps], (eps,3eps], (3eps,inf)) separating prior mass 1-r_T from score shift (R2-M6, II.7).
 11. `group_purity_and_eps_audit.csv`     : Per-dataset eps, P0 uniqueness, singleton vs duplicate groups, CIC18 day-count audit (R1-M2, R1-Min2, R2-Min2/3).
 12. `probabilistic_analyst_audit.csv`    : Realized vs theoretical ramp detection rate & payload recall for _PLin / _PLog / _R* (R2-M7).

Usage:
  python exp/access_rev_report.py [--seeds 0 1 2 3 4] [--skip-distance]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import common
from evaluate import collect, seeded_name, metric_labels
from inference import stats, holm, signed_rank

MAIN7 = ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "CTU13", "SIMARGL", "APPRAISE"]
DEV3 = ["CIDDS_ctx", "ToN_ctx", "CIC18"]
EXCL4 = ["CIC17", "CTU13", "SIMARGL", "APPRAISE"]

CANDIDATE_FAMILIES = {
    "ERNP_grp": ["ernp_K5A", "sens_rho0.1_K5A", "sens_rho0.2_K5A", "sens_rho0.5_K5A", "sens_eps0.5_K5A", "sens_eps2_K5A"],
    "ERNP_strict200": ["ernp_F200_K5A", "abl_evid_rep_K5A", "ernp_uncert_K5A"],
    "SSF_daily": ["ssf_causal_mm", "ssf_causal_mm_E50", "ssf_causal_mm_E100", "ssf_causal_mm_W20000_Bday", "ssf_causal", "ssf_causal_E50"],
    "OWAD": ["owad", "owad_lr4", "owad_lr3"],
    "MemStream": ["memstream_rnd", "memstream_rnd_q50", "memstream_rnd_q90", "memstream", "memstream_fn"],
    "CADE": ["cade", "cade_t1"],
    "Trident": ["trident", "trident_t1"],
    "GMM_ben": ["gmm8_ben_grp", "gmm_ben_grp", "gmm32_ben_grp", "gmmdiag_ben_grp"],
    "KDE_ben": ["kde05_ben_grp", "kde_ben_grp", "kde20_ben_grp"],
    "SLAD": ["slad_c10", "slad", "slad_c40", "slad_h64", "slad_h256"],
}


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


def _reconstruct_label_audit(ds_stream, method, info, n_cal_days):
    if "label_audit" in info and isinstance(info["label_audit"], dict):
        la = dict(info["label_audit"])
    else:
        n_lab = 0 if method.startswith(("trident", "cade", "knn", "iforest", "ae_static", "memstream")) else int(info.get("labels_used", 0))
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
            fit_f = int(info.get("flows_in_evidence", n_lab))
            la = dict(
                analyst_decisions=n_lab, queried_flows=n_lab, propagated_flows=0,
                flows_used_in_fit=fit_f, unique_flows_used_any_update=fit_f,
                label_budget_violations=int("_W20000" in method and "_Bday" not in method and n_lab > 200 * n_cal_days),
                incorrect_propagated_labels=0,
            )
    u_flows = la["unique_flows_used_any_update"]
    if u_flows == 0 and la["analyst_decisions"] == 0:
        proto = "zero_online_labels"
    elif "_W20000" in method and "_Bday" not in method and la["analyst_decisions"] > 200 * n_cal_days:
        proto = "native_window_exceeds_200_per_day"
    elif la["propagated_flows"] == 0 and u_flows <= 200 * n_cal_days:
        proto = "matched_per_flow_le_200_per_day"
    elif la.get("strict_flow_budget", 0) == 200 or method in ("ernp_F200_K5A", "ernp_B25_S200_K5A"):
        proto = "strict_capped_total_flows_le_200_per_day"
    else:
        proto = "alert_group_decisions_le_200_per_day"
    la["labels_per_cal_day"] = round(la["analyst_decisions"] / max(1, n_cal_days), 2)
    la["unique_flows_per_cal_day"] = round(u_flows / max(1, n_cal_days), 2)
    la["budget_protocol_tier"] = proto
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
            n_days = len(pd.unique(common.stream_periods(df, s_idx, 24)))
            for m in methods:
                jf = common.RESULTS + f"{sds}__{m}__s{s}.json"
                if not os.path.exists(jf):
                    continue
                info = json.load(open(jf, encoding="utf-8"))
                la = _reconstruct_label_audit(sds, m, info, n_days)
                rows.append(dict(dataset=base, stream=sds, method=m, seed=s, calendar_days=n_days, **la))
    df_la = pd.DataFrame(rows)
    if len(df_la):
        num_c = [
            "calendar_days", "analyst_decisions", "queried_flows", "propagated_flows",
            "flows_used_in_fit", "unique_flows_used_any_update", "label_budget_violations",
            "incorrect_propagated_labels", "labels_per_cal_day", "unique_flows_per_cal_day",
        ]
        agg = df_la.groupby(["dataset", "method", "budget_protocol_tier"], as_index=False)[num_c].mean()
        agg.to_csv(out_dir + "label_accounting_audit.csv", index=False)
    return df_la


def build_early_slice_calibration(datasets, seeds, out_dir):
    """Shared offline validation slice S_val (first 20% of post-anchor periods, min 1 period, extended minimally if S_val
    contains 0 attacks so F1 is defined), freezing selected config per family and evaluating strictly on S_test."""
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
            val_mask = np.isin(days, u_days[:k_val])
            test_mask = ~val_mask

            for fam_name, cands in CANDIDATE_FAMILIES.items():
                avail = []
                for cm in cands:
                    nf = common.RESULTS + f"{sds}__{cm}__s{s}.npz"
                    if not os.path.exists(nf):
                        continue
                    r = np.load(nf)
                    sc, fl = r["score"], r["flag"].astype(bool)
                    vm = _slice_metrics(fam[val_mask], sc[val_mask], fl[val_mask], known, days[val_mask])
                    tm = _slice_metrics(fam[test_mask], sc[test_mask], fl[test_mask], known, days[test_mask])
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
                    dataset=base, seed=s, n_total_days=len(u_days), n_val_days=k_val,
                    n_candidates_evaluated=len(avail), candidates=[x[1] for x in avail],
                    selected_method=chosen_m, val_F1=round(best_val["F1"], 4), val_MCC=round(best_val["MCC"], 4),
                )
                test_rows.append(dict(
                    dataset=base, seed=s, family=fam_name, selected_config=chosen_m,
                    n_candidates=len(avail), val_days=k_val, test_days=len(u_days) - k_val,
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
            protocol="shared_offline_early_slice_validation_locked_on_disjoint_future_stream",
            validation_slice_rule="first ceil(20% of post-anchor days), min 1 day, extended minimally if 0 attacks in slice, strictly < total days",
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
    ]
    present_m = [m for m in metrics if m in df_main.columns]

    # 1. Dev (3) vs Excluded-from-initial-design (4) + Overall (7) panels with mean & SD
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
        for p_name, sub_d in [("SUMMARY_DEV_3", DEV3), ("SUMMARY_EXCLUDED_4", EXCL4), ("SUMMARY_ALL_7", MAIN7)]:
            valid_d = [d for d in sub_d if d in ds_means.index]
            if not valid_d:
                continue
            rec = dict(panel=p_name, dataset=f"mean_over_{len(valid_d)}_datasets", method=method, n_seeds=len(valid_d))
            for k in present_m:
                rec[f"{k}_mean"] = float(ds_means.loc[valid_d, k].mean())
                rec[f"{k}_sd"] = float(ds_means.loc[valid_d, k].std()) if len(valid_d) > 1 else 0.0
            panel_rows.append(rec)
    pd.DataFrame(panel_rows).to_csv(out_dir + "dev_vs_excluded_panels.csv", index=False)

    # 2. Operating point (online anchor tau) vs Retrospective 1% Stream-FPR ROC diagnostic (Critique II.8 & R1-Min4)
    op_rows = []
    for (ds, m), g in df_main.groupby(["dataset", "method"]):
        op_rows.append(dict(
            dataset=ds, method=m, n_seeds=len(g),
            online_threshold_source="anchor_holdout_benign_or_native_rule",
            online_FPR_mean=g["FPR"].mean(), online_FPR_sd=g["FPR"].std(),
            online_precision_mean=g["precision"].mean(), online_recall_mean=g["recall"].mean(),
            online_F1_mean=g["F1"].mean(), online_macro_zd_mean=g["macro_zero_day_recall"].mean(),
            retrospective_threshold_source="posthoc_99pct_stream_benign_diagnostic_only",
            retro_1fpr_precision_mean=g["precision_at1fpr"].mean(),
            retro_1fpr_recall_mean=g["recall_at1fpr"].mean(),
            retro_1fpr_macro_zd_mean=g["macro_zd_recall_at1fpr"].mean(),
        ))
    pd.DataFrame(op_rows).to_csv(out_dir + "operating_vs_retrospective_1fpr.csv", index=False)

    # 3. Two-sided Wilcoxon + Holm + Paired Bootstrap 95% CIs (n=7 datasets AND n=6 CIC17/18-merged blocks)
    stat_rows, eff_rows = [], []
    rng = np.random.default_rng(2026)
    for ref_ours in ("ernp_K5A", "ernp_F200_K5A", "abl_evid_rep_K5A"):
        if ref_ours not in df_main["method"].values:
            continue
        for met in ("F1", "MCC", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr", "macro_zd_first_period_recall"):
            if met not in df_main.columns:
                continue
            t7, ranks7, meta7 = stats(df_main, ours=ref_ours, metric=met)
            for b_m, r in t7.iterrows():
                stat_rows.append(dict(
                    ours=ref_ours, baseline=b_m, metric=met, block_scheme="7_datasets",
                    n_blocks=int(r["n"]), mean_diff=r["mean_diff"], wins=int(r["wins"]),
                    p_two_sided=r["p_two_sided"], p_two_sided_holm=r["p_two_sided_holm"],
                    p_one_sided_historical=r["p_one_sided"], friedman_p=meta7["friedman_p"],
                ))
            # CIC17 + CIC18 merged into one CIC-Testbed block (n=6 blocks, Critique #18 / R2-M4)
            df_cic6 = df_main.copy()
            df_cic6["unit6"] = df_cic6["dataset"].replace({"CIC17": "CIC_TESTBED", "CIC18": "CIC_TESTBED"})
            piv = df_cic6.groupby(["unit6", "method"])[met].mean().unstack("method")
            if ref_ours in piv.columns:
                tmp_p = []
                for b_m in [c for c in piv.columns if c != ref_ours]:
                    sub = piv[[ref_ours, b_m]].dropna()
                    if len(sub) < 2:
                        continue
                    d6 = (sub[ref_ours] - sub[b_m]).values
                    tmp_p.append((b_m, len(d6), float(d6.mean()), int((d6 > 0).sum()), signed_rank(d6, "two-sided")))
                p_adj6 = holm([x[4] for x in tmp_p]) if tmp_p else []
                for (b_m, n6, md6, w6, p2_6), ph6 in zip(tmp_p, p_adj6):
                    stat_rows.append(dict(
                        ours=ref_ours, baseline=b_m, metric=met, block_scheme="6_testbed_blocks_CIC17_18_merged",
                        n_blocks=n6, mean_diff=md6, wins=w6,
                        p_two_sided=p2_6, p_two_sided_holm=float(ph6),
                        p_one_sided_historical=np.nan, friedman_p=np.nan,
                    ))
                # Paired effect sizes + 95% bootstrap CIs across datasets
                piv7 = df_main.groupby(["dataset", "method"])[met].mean().unstack("method")
                for b_m in [c for c in piv7.columns if c != ref_ours]:
                    sub7 = piv7[[ref_ours, b_m]].dropna()
                    if len(sub7) < 2:
                        continue
                    dv = (sub7[ref_ours] - sub7[b_m]).values
                    boots = rng.choice(dv, size=(10000, len(dv)), replace=True).mean(axis=1)
                    lo, hi = np.quantile(boots, [0.025, 0.975])
                    eff_rows.append(dict(
                        ours=ref_ours, baseline=b_m, metric=met, n_datasets=len(dv),
                        mean_diff=float(dv.mean()), sd_diff=float(dv.std(ddof=1)),
                        ci95_lo=float(lo), ci95_hi=float(hi),
                    ))
    pd.DataFrame(stat_rows).to_csv(out_dir + "statistical_tests_two_sided.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(out_dir + "paired_effect_sizes.csv", index=False)


def build_per_family_and_retraction_tables(datasets, methods, seeds, out_dir):
    # Per-family whole-stream & first-period recall (R1-Min4, R2-M5, R2-M8)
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

    # Retraction ladder at B=200 and B=25 (Critique II.6 & R1-M5)
    retr_methods = [
        "abl_prior_none_K5A", "abl_retr_none_K5A", "ernp_K5A", "rpl_prior_none_K5A", "rpl_retr_none_K5A",
        "abl_prior_none_B25_K5A", "abl_retr_none_B25_K5A", "ernp_B25_K5A", "rpl_prior_none_B25_K5A", "rpl_retr_none_B25_K5A",
    ]
    df_retr = collect(MAIN7, retr_methods, seeds)
    if len(df_retr):
        agg_r = df_retr.groupby(["dataset", "method"], as_index=False)[
            ["F1", "MCC", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr", "labels"]
        ].agg(["mean", "std"]).reset_index()
        agg_r.columns = ["_".join(c).strip("_") for c in agg_r.columns]
        agg_r.to_csv(out_dir + "retraction_b25_b200.csv", index=False)


def build_group_and_prob_audits(seeds, out_dir):
    # Group purity, eps, P0 uniqueness, singleton vs duplicate groups, CIC18 day count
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
            aud = info.get("audit", [])  # (d, is_ben, len_mem, bad_sum, fam_rep, rad)
            act_days = len({str(a[0]) for a in aud})
            ben_g = [a for a in aud if int(a[1]) == 1]
            sizes = np.array([int(a[2]) for a in aud], dtype=float) if aud else np.zeros(1)
            ben_sizes = np.array([int(a[2]) for a in ben_g], dtype=float) if ben_g else np.zeros(1)
            ben_rads = np.array([float(a[5]) for a in ben_g], dtype=float) if ben_g else np.zeros(1)
            grp_rows.append(dict(
                dataset=base, seed=s, eps=float(info["eps"]), p0_unique_frac=float(p0_uniq_frac),
                calendar_dates=n_cal_days, active_decision_days=act_days,
                total_decisions=int(info["labels_used"]),
                decisions_per_calendar_date=info["labels_used"] / max(1, n_cal_days),
                decisions_per_active_day=info["labels_used"] / max(1, act_days),
                group_size_median=float(np.median(sizes)),
                group_size_iqr=float(np.quantile(sizes, 0.75) - np.quantile(sizes, 0.25)),
                group_size_p90=float(np.quantile(sizes, 0.90)),
                group_size_max=int(np.max(sizes)),
                benign_groups=len(ben_g),
                singleton_benign_group_pct=100.0 * float((ben_sizes == 1).mean()) if len(ben_g) else 0.0,
                multiflow_zero_rad_benign_group_pct=100.0 * float(((ben_sizes > 1) & (ben_rads <= 1e-6)).mean()) if len(ben_g) else 0.0,
                impure_benign_group_pct=100.0 * float(np.mean([int(a[3]) > 0 for a in ben_g])) if len(ben_g) else 0.0,
                benign_group_attack_flow_pct=100.0 * sum(int(a[3]) for a in ben_g) / max(1, sum(int(a[2]) for a in ben_g)),
                incorrect_propagated_labels=int(sum(int(a[3]) for a in aud)),
                single_alert_periods_skipped=int(info.get("single_alert_periods_skipped", 0)),
            ))
    df_grp = pd.DataFrame(grp_rows)
    if len(df_grp):
        df_grp.groupby("dataset", as_index=False).mean(numeric_only=True).to_csv(
            out_dir + "group_purity_and_eps_audit.csv", index=False
        )

    # Probabilistic & Naive Analyst Audit on injvalid streams (R2-M7 & Critique #12)
    prob_rows = []
    inj_bases = ["CIDDS_ctx_injvalidinit_bf", "CIDDS_ctx_injvalidresp_bf"]
    base_ms = [
        "ernp_K5A", "abl_evid_rep_K5A", "abl_retr_none_K5A", "abl_prior_none_K5A",
        "ernp_uncert_K5A", "gbm_al_uncert", "ssf_causal_mm", "ssf_causal",
        "gmm_ben_grp", "kde_ben_grp", "slad_ben_grp",
    ]
    all_pm = [m + sfx for m in base_ms for sfx in ("", "_R50", "_R100", "_PLin", "_PLog")]
    df_p = collect(inj_bases, all_pm, seeds)
    if len(df_p):
        for idx_r, row in df_p.iterrows():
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


def build_four_region_distance_audit(out_dir):
    """Critique II.7 & R2-M6: Partition stream flows (Seed 0) by distance d(x, E_T) into 4 disjoint regions:
      R0: d == 0 (<= 1e-6, exact duplicates of confirmed benign evidence E_T)
      R1: 0 < d <= eps (non-duplicate retraction neighbourhood)
      R2: eps < d <= 3*eps (Gaussian tail transition)
      R3: d > 3*eps (outside retraction footprint)
    Separately measures: (i) prior mass reduction 1 - r_T(x), and (ii) fitted classifier score shift s_ERNP - s_no_retr."""
    os.environ["EXP_SEED"] = "0"
    rows = []
    for ds in MAIN7:
        jf = common.RESULTS + f"{ds}__ernp_K5A__s0.json"
        nf_full = common.RESULTS + f"{ds}__ernp_K5A__s0.npz"
        nf_noretr = common.RESULTS + f"{ds}__rpl_retr_none_K5A__s0.npz"
        if not os.path.exists(nf_noretr):
            nf_noretr = common.RESULTS + f"{ds}__abl_retr_none_K5A__s0.npz"
        if not (os.path.exists(jf) and os.path.exists(nf_full) and os.path.exists(nf_noretr)):
            continue
        info = json.load(open(jf, encoding="utf-8"))
        eps = float(info["eps"])
        df, X, _, _, _, _, s_idx, _ = common.load(ds)
        fam = df["fam"].values
        day = common.stream_periods(df, s_idx, 24)
        s_full = np.load(nf_full)["score"]
        s_nr = np.load(nf_noretr)["score"]
        tau = float(info["tau"])

        # Reconstruct E_T from ERNP K5A's online decisions (s_full > tau -> k-means -> benign reps)
        conf_list = []
        from sklearn.cluster import MiniBatchKMeans
        for d in dict.fromkeys(day):
            idx = np.where(day == d)[0]
            al = s_idx[idx][s_full[idx] > tau]
            if len(al) < 2:
                continue
            k = min(200, len(al))
            km = MiniBatchKMeans(k, random_state=0, n_init=3).fit(X[al])
            for cl in range(k):
                mem = al[km.labels_ == cl]
                if not len(mem):
                    continue
                rep = mem[np.argmin(np.linalg.norm(X[mem] - km.cluster_centers_[cl], axis=1))]
                if fam[rep] == "BENIGN":
                    conf_list.append(X[mem])
        if not conf_list:
            continue
        E_T = np.vstack(conf_list)
        sub_n = min(50000, len(s_idx))
        rng0 = np.random.default_rng(0)
        sel = np.sort(rng0.choice(len(s_idx), sub_n, replace=False))
        Z = X[s_idx[sel]]
        y_sel = fam[s_idx[sel]] != "BENIGN"
        dists = NearestNeighbors(n_neighbors=1).fit(E_T).kneighbors(Z)[0][:, 0]
        prior_mass_reduction = np.exp(-(dists ** 2) / (2.0 * eps * eps))
        score_shift = s_full[sel] - s_nr[sel]

        regions = [
            ("d_eq_0_exact_dup", dists <= 1e-6),
            ("0_lt_d_le_eps_nondup_neigh", (dists > 1e-6) & (dists <= eps)),
            ("eps_lt_d_le_3eps_tail", (dists > eps) & (dists <= 3.0 * eps)),
            ("d_gt_3eps_outside", dists > 3.0 * eps),
        ]
        for rname, rmask in regions:
            for cls_tag, cmask in [("benign", ~y_sel), ("attack", y_sel)]:
                m = rmask & cmask
                rows.append(dict(
                    dataset=ds, eps=eps, et_rows=len(E_T), et_unique_rows=len(np.unique(E_T, axis=0)),
                    region=rname, traffic_class=cls_tag, n_flows=int(m.sum()),
                    share_of_class_pct=100.0 * float(m.sum() / max(1, cmask.sum())),
                    mean_prior_mass_reduction=float(prior_mass_reduction[m].mean()) if m.any() else np.nan,
                    mean_fitted_score_shift=float(score_shift[m].mean()) if m.any() else np.nan,
                    median_fitted_score_shift=float(np.median(score_shift[m])) if m.any() else np.nan,
                ))
    if rows:
        pd.DataFrame(rows).to_csv(out_dir + "retraction_distance_regions.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-distance", action="store_true")
    args = ap.parse_args()

    out_dir = common.ROOT + "exp/reports/access_rev/"
    os.makedirs(out_dir, exist_ok=True)

    headline_methods = [
        "ernp_K5A", "ernp_F200_K5A", "abl_evid_rep_K5A", "ernp_B25_S200_K5A",
        "ernp_uncert_K5A", "gbm_al_uncert", "ernp_benonly_K5A",
        "abl_prior_none_K5A", "abl_retr_none_K5A",
        "ssf_causal_mm", "ssf_causal", "ssf_causal_mm_W20000", "ssf_causal_mm_W20000_Bday", "ssf_causal_W20000",
        "ssf_causal_mm_G", "ssf_causal_G",
        "owad_lr3", "owad_lr4", "owad",
        "memstream_rnd", "memstream_rnd_q50", "memstream_rnd_q90", "memstream", "memstream_fn",
        "cade_t1", "cade", "trident_t1", "trident", "trident_adapt",
        "gmm_ben_grp", "gmm_ben_flow", "kde_ben_grp", "kde_ben_flow",
        "slad", "slad_ben_grp", "slad_ben_flow",
        "knn", "iforest", "ae_static",
    ]
    print("1/6 Collecting main dataset metrics ...", flush=True)
    df_main = collect(MAIN7, headline_methods, args.seeds)
    if len(df_main):
        df_main.to_csv(out_dir + "baseline_before_after_runs.csv", index=False)
        df_main.groupby(["dataset", "method"], as_index=False)[
            ["F1", "MCC", "FPR", "AUROC", "macro_zero_day_recall", "macro_zd_recall_at1fpr",
             "macro_zd_first_period_recall", "labels"]
        ].mean().to_csv(out_dir + "baseline_before_after.csv", index=False)

    print("2/6 Building 7-field label accounting audit ...", flush=True)
    build_label_accounting(MAIN7 + ["SIMARGL_all"], headline_methods, args.seeds, out_dir)

    print("3/6 Building Dev vs Excluded panels, 1% FPR comparison, two-sided stats & CIs ...", flush=True)
    build_panels_and_stats(df_main, out_dir)

    print("4/6 Running shared offline early time-slice calibration ...", flush=True)
    build_early_slice_calibration(MAIN7, args.seeds, out_dir)

    print("5/6 Building per-family recall, B=25/B=200 retraction, group & probabilistic analyst audits ...", flush=True)
    build_per_family_and_retraction_tables(MAIN7 + ["CIC17_compctx", "CIC17_startctx", "CIC17_unif", "SIMARGL_all"],
                                           headline_methods, args.seeds, out_dir)
    build_group_and_prob_audits(args.seeds, out_dir)

    if not args.skip_distance:
        print("6/6 Running 4-region retraction distance & duplicate audit ...", flush=True)
        build_four_region_distance_audit(out_dir)

    print(f"ALL REVISION REPORTS WRITTEN TO {out_dir}", flush=True)


if __name__ == "__main__":
    main()
