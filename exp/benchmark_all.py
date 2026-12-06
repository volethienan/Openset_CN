"""Unified Runtime & Memory Benchmark across all 7 datasets (R1-Major 6, R2-Minor 8 & 9, Critique #15).

Measures on identical hardware in isolated per-run subprocesses (writing to `exp/results_bench/` so existing `exp/results/`
are never modified):
  * `init_train_s`          : initial anchor training wall-clock time (s)
  * `mean_period_update_s`  : mean online adaptation/refit wall-clock time per active period (s)
  * `max_period_update_s`   : max online adaptation/refit wall-clock time across periods (s)
  * `score_us_per_flow`     : per-flow inference latency (microseconds / flow)
  * `score_flows_per_s`     : inference throughput (flows / second)
  * `peak_ram_mb`           : peak process resident/working-set RAM (MB)
  * `peak_gpu_vram_mb`      : peak PyTorch CUDA allocated memory (MB, 0 on CPU)
  * `et_final_rows` / `et_array_mb` / `et_knn_index_mb` : actual memory of ERNP's unwindowed retraction set E_T in MB

Outputs:
  * `exp/reports/benchmark_revision_runs.csv`
  * `exp/reports/benchmark_revision_summary.csv`
  * `exp/reports/retraction_memory_profile.json`

Usage:
  python exp/benchmark_all.py [--seeds 0] [--datasets CIDDS_ctx ToN_ctx CIC17 CIC18 CTU13 SIMARGL APPRAISE] [--threads 4]
"""
import os, sys, json, time, shutil, argparse, subprocess
import numpy as np, pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
import common
from evaluate import seeded_name

MAIN_DATASETS = ["CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "CTU13", "SIMARGL", "APPRAISE"]

BENCH_SPECS = [
    ("ernp_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--name", "ernp_K5A"]),
    ("ernp_F200_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--strict_flow_budget", "200", "--strict_flow_mode", "seq", "--name", "ernp_F200_K5A"]),
    ("ernp_B25_S200_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--budget", "25", "--flow_cap", "200", "--strict_flow_budget", "200", "--name", "ernp_B25_S200_K5A"]),
    ("abl_evid_rep_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--evidence", "rep", "--name", "abl_evid_rep_K5A"]),
    ("ernp_topal_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--perflow_alert", "1", "--strict_flow_budget", "200", "--name", "ernp_topal_K5A"]),
    ("ernp_dedup_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--dedup_retr", "1", "--name", "ernp_dedup_K5A"]),
    ("ernp_uncert_K5A", "cpu", ["ernp_rev.py", "{ds}", "--n_prior", "5", "--keep", "A", "--uncertainty", "1", "--strict_flow_budget", "200", "--name", "ernp_uncert_K5A"]),
    ("gbm_al_uncert", "cpu", ["ernp_rev.py", "{ds}", "--prior", "none", "--keep", "A", "--uncertainty", "1", "--strict_flow_budget", "200", "--name", "gbm_al_uncert"]),
    ("ssf_causal_mm", "gpu", ["baselines/sota.py", "{ds}", "ssf_causal_mm"]),
    ("owad_lr3", "gpu", ["baselines/sota.py", "{ds}", "owad_lr3"]),
    ("memstream_rnd", "gpu", ["baselines/sota.py", "{ds}", "memstream_rnd"]),
    ("cade_t1", "gpu", ["baselines/sota.py", "{ds}", "cade_t1"]),
    ("trident_t1", "gpu", ["baselines/sota.py", "{ds}", "trident_t1"]),
    ("gmm_ben_grp", "cpu", ["baselines/density_al.py", "{ds}", "gmm_ben_grp"]),
    ("kde_ben_grp", "gpu", ["baselines/density_al.py", "{ds}", "kde_ben_grp"]),
    ("slad", "gpu", ["baselines/slad.py", "{ds}", "slad"]),
    ("slad_ben_grp", "gpu", ["baselines/slad.py", "{ds}", "slad_ben_grp"]),
    ("knn", "cpu", ["baselines/classic.py", "{ds}", "knn"]),
    ("iforest", "cpu", ["baselines/classic.py", "{ds}", "iforest"]),
    ("ae_static", "gpu", ["baselines/classic.py", "{ds}", "ae_static"]),
]


def extract_row(base_ds, stream_ds, method, seed_val, wall_s, info):
    tm = info.get("timing", {})
    rm = info.get("retraction_mem", {})
    init_s = tm.get("init_s", np.nan)
    upd_mean = tm.get("online_fit_mean_s", tm.get("update_s_mean", np.nan))
    upd_max = tm.get("fit_max_s", np.nan)
    fps = tm.get("score_flows_per_s", np.nan)
    us_pf = tm.get("score_us_per_flow", (1e6 / fps if fps and fps > 0 else np.nan))
    return dict(
        dataset=base_ds,
        stream=stream_ds,
        method=method,
        seed=seed_val,
        wall_total_s=round(float(wall_s), 3),
        init_train_s=round(float(init_s), 4) if pd.notna(init_s) else np.nan,
        mean_period_update_s=round(float(upd_mean), 4) if pd.notna(upd_mean) else 0.0,
        max_period_update_s=round(float(upd_max), 4) if pd.notna(upd_max) else np.nan,
        score_us_per_flow=round(float(us_pf), 3) if pd.notna(us_pf) else np.nan,
        score_flows_per_s=round(float(fps), 1) if pd.notna(fps) else np.nan,
        peak_ram_mb=info.get("peak_mem_mb", np.nan),
        peak_gpu_vram_mb=info.get("peak_gpu_mb", 0.0),
        et_final_rows=rm.get("final_rows", 0),
        et_unique_rows=rm.get("final_unique_rows", 0),
        et_array_mb=rm.get("final_array_mb", 0.0),
        et_knn_index_mb=rm.get("final_knn_index_mb", 0.0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=MAIN_DATASETS)
    ap.add_argument("--methods", nargs="+", default=[m for m, _, _ in BENCH_SPECS])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu-id", default="0")
    ap.add_argument("--keep-npz", action="store_true")
    args = ap.parse_args()

    bench_dir = common.ROOT + "exp/results_bench/"
    rep_dir = common.ROOT + "exp/reports/"
    os.makedirs(bench_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)

    spec_map = {m: (pool, cmd) for m, pool, cmd in BENCH_SPECS}
    rows = []
    retr_profiles = {}

    for base_ds in args.datasets:
        for s in args.seeds:
            sds = seeded_name(base_ds, s)
            if not os.path.exists(common.STREAMS + f"{sds}.parquet"):
                continue
            for m in args.methods:
                if m not in spec_map:
                    raise ValueError(f"Unknown benchmark method: {m}")
                pool, cmd_tpl = spec_map[m]
                jpath = f"{bench_dir}{sds}__{m}__s{s}.json"
                npath = f"{bench_dir}{sds}__{m}__s{s}.npz"
                if os.path.exists(jpath):
                    info = json.load(open(jpath, encoding="utf-8"))
                    wall_s = info.get("bench_wall_s", info.get("seconds", np.nan))
                else:
                    cmd = [sys.executable] + [c.format(ds=sds) for c in cmd_tpl]
                    env = dict(os.environ, EXP_SEED=str(s), EXP_RESULTS=bench_dir)
                    for tv in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                        env[tv] = str(args.threads)
                    if pool == "cpu":
                        env["CUDA_VISIBLE_DEVICES"] = ""
                    elif args.gpu_id:
                        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
                    t0 = time.time()
                    rc = subprocess.call(cmd, cwd=EXP, env=env)
                    wall_s = time.time() - t0
                    if rc != 0 or not os.path.exists(jpath):
                        print(f"ERR benchmark {sds} {m} s{s}", flush=True)
                        continue
                    info = json.load(open(jpath, encoding="utf-8"))
                    info["bench_wall_s"] = round(wall_s, 3)
                    json.dump(info, open(jpath, "w", encoding="utf-8"), default=str)
                    if not args.keep_npz and os.path.exists(npath):
                        os.remove(npath)
                rows.append(extract_row(base_ds, sds, m, s, wall_s, info))
                if "retraction_mem" in info and info["retraction_mem"].get("final_rows", 0) > 0:
                    retr_profiles[f"{sds}__{m}__s{s}"] = info["retraction_mem"]

    df_runs = pd.DataFrame(rows)
    df_runs.to_csv(rep_dir + "benchmark_revision_runs.csv", index=False)
    if len(df_runs):
        num_cols = [
            "wall_total_s", "init_train_s", "mean_period_update_s", "max_period_update_s",
            "score_us_per_flow", "score_flows_per_s", "peak_ram_mb", "peak_gpu_vram_mb",
            "et_final_rows", "et_unique_rows", "et_array_mb", "et_knn_index_mb",
        ]
        summary = df_runs.groupby(["dataset", "method"], as_index=False)[num_cols].mean()
        summary.to_csv(rep_dir + "benchmark_revision_summary.csv", index=False)
        print(summary.to_string(index=False), flush=True)
    with open(rep_dir + "retraction_memory_profile.json", "w", encoding="utf-8") as f:
        json.dump(retr_profiles, f, indent=2)
    print(f"Wrote benchmark reports to {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
