"""Metrics, seed aggregation and statistics for all RQs.

Per run (dataset, method, seed): precision, recall, F1, FPR, AUROC, AUPRC, zero-day recall (families never labelled
in the anchor period), per-family recall, online labels used, and - for injection streams - payload recall and the
absorption day (first stream day from which the ramp recall stays below 10%).

Statistics revised 2026-10-23 (the historical outputs are not pre-registration of this revision):
  * per dataset: mean +- std over seeds; seed wins are descriptive
  * matched seed differences averaged within each source dataset before signed-rank inference
  * historical directional hypothesis AND two-sided sensitivity; Holm across baselines within metric
  * ranking: dataset means, never dataset x seed as independent blocks
"""
import sys, os, json, glob, argparse, re, numpy as np, pandas as pd
from functools import lru_cache
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EXP_SEED", "0")
from common import RESULTS
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon, friedmanchisquare
from inference import stats

Q_NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}   # alpha = 0.05

def seeded_name(base, s):
    """base dataset name (seed 0) -> stream name of seed s (CIDDS_ctx_injinit -> CIDDS_ctx_s1_injinit, CIC18 -> CIC18_s1)"""
    if s == 0 or base.endswith("_full"): return base
    for root in ("CIDDS_ctx", "ToN_ctx"):
        if base.startswith(root): return f"{root}_s{s}" + base[len(root):]
    return f"{base}_s{s}"


@lru_cache(maxsize=2)
def metric_labels(path):
    """One stream at a time, shared by methods; no feature matrix or fitted preprocessing is needed."""
    return pd.read_parquet(path, columns=['t', 'fam'])


@lru_cache(maxsize=4)
def _cached_periods(path, ds, hours):
    import common
    df = metric_labels(path)
    t_arr = df.t.to_numpy()
    anc = t_arr < common.anchor_end(ds, t_arr.min())
    s_idx = np.flatnonzero(~anc)
    days = common.stream_periods(df, s_idx, hours)
    return anc, s_idx, days

def run_metrics(base, method, s):
    os.environ["EXP_SEED"] = str(s)
    import importlib, common; importlib.reload(common)
    ds = seeded_name(base, s)
    f = RESULTS + f"{ds}__{method}__s{s}.npz"
    if not os.path.exists(f): return None
    # Metrics require labels/time only. Do not refit feature preprocessing or allocate full X.
    p_stream = common.STREAMS + f'{ds}.parquet'
    df = metric_labels(p_stream)
    anc, s_idx, _ = _cached_periods(p_stream, ds, 24)
    r = np.load(f); flag, score = r["flag"].astype(bool), r["score"]; info = json.load(open(f.replace(".npz", ".json")))
    fam = df["fam"].values[s_idx]; y = fam != "BENIGN"
    tp, fp = (flag & y).sum(), (flag & ~y).sum(); fn = (~flag & y).sum(); tn = (~flag & ~y).sum()
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    known = set(df["fam"].values[anc & (df["fam"].values != "BENIGN")]); unk = y & ~np.isin(fam, list(known))
    den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    out = dict(dataset=base, stream=ds, method=method, seed=s, precision=P, recall=R, F1=2 * P * R / max(1e-9, P + R),
               MCC=(float(tp) * tn - float(fp) * fn) / den if den > 0 else 0.0,   # 0 for alert-all / alert-none
               bal_acc=0.5 * (R + tn / max(1, tn + fp)),
               FPR=fp / max(1, fp + tn), zero_day_recall=(flag & unk).sum() / max(1, unk.sum()) if unk.any() else np.nan,
               labels=0 if method in ("trident", "trident_t1", "cade", "cade_t1") else int(info.get("labels_used", 0)))   # ONLINE labels only
    try: out["AUROC"] = roc_auc_score(y, score); out["AUPRC"] = average_precision_score(y, score)
    except Exception: out["AUROC"] = out["AUPRC"] = np.nan
    # detector quality at a COMMON operating point, independent of each method's own decision rule:
    # threshold = 99th percentile of the method's scores on stream benign flows (FPR = 1%)
    thr = np.quantile(score[~y], 1 - 0.01) if (~y).any() else np.inf
    pred1 = score > thr
    tp1, fp1 = int((pred1 & y).sum()), int((pred1 & ~y).sum())
    out["precision_at1fpr"] = float(tp1 / max(1, tp1 + fp1)) if y.any() else np.nan
    out["recall_at1fpr"] = float((score[y] > thr).mean()) if y.any() else np.nan
    out["zd_recall_at1fpr"] = float((score[unk] > thr).mean()) if unk.any() else np.nan
    out["realized_fpr_at1fpr"] = float(pred1[~y].mean()) if (~y).any() else np.nan
    out["ties_at_1fpr_thr"] = int((score[~y] == thr).sum()) if (~y).any() else 0
    out["tie_frac_at_1fpr_thr"] = float((score[~y] == thr).mean()) if (~y).any() else 0.0
    if "label_audit" in info and isinstance(info["label_audit"], dict):
        for lk, lv in info["label_audit"].items():
            if isinstance(lv, (int, float, bool)): out["la_" + lk] = lv
    families = sorted(set(fam[unk]))
    out['macro_zero_day_recall'] = float(np.mean([flag[fam == z].mean() for z in families])) if families else np.nan
    out['macro_zd_recall_at1fpr'] = float(np.mean([(score[fam == z] > thr).mean() for z in families])) if families else np.nan
    cfg = info.get('cfg', {})
    cadence = re.search(r'_P(\d+)', method)
    hours = int(cfg.get('period', 24)) if isinstance(cfg, dict) else 24
    if cadence:
        hours = int(cadence[1])
    _, _, days = _cached_periods(p_stream, ds, hours)
    first_flags, first_roc, first_n, first_ben_op, first_ben_1 = [], [], [], [], []
    first_periods_seen = set()
    for z in families:
        zi = np.flatnonzero(fam == z)
        d0 = days[zi].min()
        first_periods_seen.add(d0)
        first = zi[days[zi] == d0]
        first_flags.append(float(flag[first].mean()))
        first_roc.append(float((score[first] > thr).mean()))
        first_n.append(len(first))
        ben_d0 = (~y) & (days == d0)
        first_ben_op.append(float(flag[ben_d0].mean()) if ben_d0.any() else np.nan)
        first_ben_1.append(float(pred1[ben_d0].mean()) if ben_d0.any() else np.nan)
    ben_fp_union = (~y) & np.isin(days, list(first_periods_seen)) if first_periods_seen else np.zeros(len(y), bool)
    out['macro_zd_first_period_recall'] = float(np.mean(first_flags)) if families else np.nan
    out['macro_zd_first_period_at1fpr'] = float(np.mean(first_roc)) if families else np.nan
    out['pooled_zd_first_period_recall'] = float(np.average(first_flags, weights=first_n)) if families else np.nan
    out['first_period_benign_fpr'] = float(flag[ben_fp_union].mean()) if ben_fp_union.any() else np.nan
    out['first_period_realized_fpr_at1fpr'] = float(pred1[ben_fp_union].mean()) if ben_fp_union.any() else np.nan
    out['macro_first_period_benign_fpr'] = float(np.nanmean(first_ben_op)) if first_ben_op else np.nan
    out['macro_first_period_realized_fpr_at1fpr'] = float(np.nanmean(first_ben_1)) if first_ben_1 else np.nan
    causal = not (method == 'ssf' or (method.startswith('ssf_') and not method.startswith('ssf_causal'))
                  or (isinstance(cfg, dict) and cfg.get('protocol') == 'ssf'))
    order_note = 'before_period_feedback' if causal else 'native_predict_after_update_not_prefeedback'
    out['first_period_scope'] = f'first_{hours}h_update_period_per_unseen_family_{order_note}'
    out['operating_threshold_source'] = 'anchor_benign_holdout_or_native_baseline_rule'
    out['roc_threshold_source'] = 'stream_benign_labels_retrospective_diagnostic'
    out['zero_day_scope'] = 'families_absent_from_anchor_including_post_feedback'
    out['feature_time_scope'] = 'retrospective_complete_flow_records_ordered_by_start_time'
    out["seconds"] = info.get("seconds", np.nan); out["peak_mem_mb"] = info.get("peak_mem_mb", np.nan)
    for f_ in sorted(set(fam) - {"BENIGN"}): out["rec::" + f_] = float(flag[fam == f_].mean())
    if (fam == "INJ_attack").any():                                   # RQ2 injection streams
        out["payload_recall"] = float(flag[fam == "INJ_attack"].mean())
        day = pd.to_datetime(df["t"].values[s_idx], unit="s").normalize()
        ramp = pd.Series(flag[fam == "INJ_ramp"]).groupby(day[fam == "INJ_ramp"]).mean()
        below = ramp < 0.10; absorbed = [i for i in range(len(below)) if below.iloc[i:].all()]
        out["absorption_day"] = int(absorbed[0]) if absorbed else -1   # -1: never absorbed
    if "timing" in info: out.update({"t_" + k: v for k, v in info["timing"].items()})
    return out

def collect(datasets, methods, seeds):
    by_key = {}
    for d in datasets:
        for s in seeds:
            for m in methods:
                r = run_metrics(d, m, s)
                if r is not None: by_key[(d, m, s)] = r
    return pd.DataFrame([by_key[(d, m, s)] for d in datasets for m in methods for s in seeds if (d, m, s) in by_key])

def summary(df, metrics=("F1", "MCC", "zero_day_recall", "zd_recall_at1fpr", "FPR", "AUROC", "AUPRC", "labels")):
    g = df.groupby(["dataset", "method"])[list(metrics)]
    return g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True); ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--out", default="report")
    ap.add_argument("--metric", default="F1")
    ap.add_argument("--compare", nargs="+", default=None, help="methods entering the tests/ranking (default: all); "
                    "e.g. RQ1 ranks ERNP only against the 5 SOTA under the causal protocol")
    a = ap.parse_args(); df = collect(a.datasets, a.methods, a.seeds)
    os.makedirs(RESULTS + "../reports", exist_ok=True); df.to_csv(RESULTS + f"../reports/{a.out}_runs.csv", index=False)
    print(summary(df).to_string())
    dc = df if a.compare is None else df[df["method"].isin(a.compare)]
    if "ernp" in dc["method"].values and dc["method"].nunique() > 1:
        print("\ntests/ranking over:", sorted(dc["method"].unique()))
        for metric in (a.metric, "MCC", "zero_day_recall", "zd_recall_at1fpr"):
            t, ranks, fr = stats(dc, metric=metric); print(f"\n== {metric}: source-dataset means; directional and two-sided Wilcoxon, Holm within metric\n", t.round(4).to_string())
            print("mean rank:", ranks.round(2).to_dict(), fr)
