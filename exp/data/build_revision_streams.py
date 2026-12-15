"""Build protocol-realism evaluation streams (RQ5) directly from `mock/streams/CIC17_full.parquet` and `mock/streams/CIC17*.parquet`.

Requires NO external `dataraw/` directory (runs identically on local machine and university server):
  1. `CIC17_compctx[_s{1..4}].parquet`:
       Exact sampled rows of `CIC17[_s{0..4}].parquet`, with context features `f_90..f_99` recomputed on the full
       2,099,976-flow unsampled trace counting ONLY strictly completed prior flows (`end_j < start_i`, where
       `end_j = start_j + duration_j` recovered from `t` and `f_0 = log1p(duration_us)`). Current flow i contributes
       its 5-tuple arrival (+1 to n_src, n_dst, n_pair so fan-out n_src/n_pair is well-defined) and ZERO uncompleted bytes.
  2. `CIC17_startctx[_s{1..4}].parquet`:
       Matched control recomputing start-time context (`start_j <= start_i`, including ties and current bytes) from the
       exact same `CIC17_full.parquet` columns (`t`, `src`, `dst`, `f_3`, `f_4`), isolating the causal completion effect
       with zero float32-vs-CSV rounding confound.
  3. `CIC17_unif[_s{1..4}].parquet`:
       Pure uniform Bernoulli subsample (`r = 300_000 / N_full`, `MIN_FAM = 0`, zero use of attack labels during sampling)
       from `CIC17_full.parquet` for seeds 0..4. Writes `exp/reports/cic17_unif_audit.json` documenting full vs per-seed
       family counts and any rare families absent from a given seed's stream.

Usage:
  python exp/data/build_revision_streams.py [--seeds 0 1 2 3 4] [--only compctx startctx unif]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.join(EXP, "data"))
import common
import prepare_ctx as P_CTX

WINDOWS_MS = (10_000, 120_000)
TARGET_CIC17 = 300_000


def completed_window_stats(key, query_start_ms, event_end_ms, val=None, windows=WINDOWS_MS):
    """For each flow i at query_start_ms[i], count completed prior flows j with same key and
    query_start_ms[i] - W < event_end_ms[j] < query_start_ms[i]. Current flow i adds +1 to flow counts (5-tuple known
    at first packet) and 0 to completed bytes."""
    assert key.max() < 2 ** 30, "key too large for (key << 32) packing"
    o_ev = np.lexsort((event_end_ms, key))
    t0 = int(min(query_start_ms.min(), event_end_ms.min()))
    k_ev = key[o_ev].astype(np.int64) << 32
    comp_ev = k_ev | (event_end_ms[o_ev] - t0).astype(np.int64)
    cs = np.concatenate([[0.0], np.cumsum(val[o_ev], dtype=np.float64)]) if val is not None else None

    q_rel = (query_start_ms - t0).astype(np.int64)
    k_q = key.astype(np.int64) << 32
    right = np.searchsorted(comp_ev, k_q + q_rel, side="left")  # strictly event_end_ms < query_start_ms
    res = []
    for W in windows:
        left = np.searchsorted(comp_ev, k_q + np.maximum(q_rel - W + 1, 0), side="left")
        cnt = (right - left).astype(np.float64) + 1.0
        out = [cnt]
        if cs is not None:
            out.append(np.maximum(cs[right] - cs[left], 0.0))
        res.append(out)
    return res


def completed_ctx_features(t_ms, end_ms, src, dst, byts):
    pair = pd.factorize(src.astype(np.int64) * 1_048_576 + dst)[0].astype(np.int64)
    S = completed_window_stats(src, t_ms, end_ms, byts)
    D = completed_window_stats(dst, t_ms, end_ms)
    Pp = completed_window_stats(pair, t_ms, end_ms)
    cols = []
    for w in range(len(WINDOWS_MS)):
        n_src, b_src = S[w]; n_dst = D[w][0]; n_pair = Pp[w][0]
        cols += [np.log1p(n_src), np.log1p(n_dst), np.log1p(n_pair), np.log1p(b_src), np.log1p(n_src / n_pair)]
    return np.column_stack(cols).astype(np.float32)


def extract_full_timing_and_bytes(full_df):
    """Recover start_ms, end_ms, src_id, dst_id, and total bytes from CIC17_full.parquet."""
    t_ms = np.floor(full_df["t"].values.astype(np.float64) * 1000.0 + 1e-6).astype(np.int64)
    dur_us = np.expm1(np.maximum(full_df["f_0"].values.astype(np.float64), 0.0))
    dur_ms = np.round(dur_us / 1000.0).astype(np.int64)
    end_ms = t_ms + np.maximum(dur_ms, 0)
    byts = (np.expm1(np.maximum(full_df["f_3"].values.astype(np.float64), 0.0))
            + np.expm1(np.maximum(full_df["f_4"].values.astype(np.float64), 0.0)))
    ids, _ = pd.factorize(np.r_[full_df["src"].values, full_df["dst"].values])
    n = len(full_df)
    src_id, dst_id = ids[:n].astype(np.int64), ids[n:].astype(np.int64)
    return t_ms, end_ms, src_id, dst_id, byts


def match_seed_rows_to_full(samp_df, full_index_df, match_cols):
    """Exact row mapping from sampled CIC17[_s{s}] back to CIC17_full, handling identical-tuple ties via cumcount."""
    s_key = samp_df[match_cols].copy()
    s_key["_dup"] = s_key.groupby(match_cols, sort=False).cumcount()
    merged = s_key.merge(full_index_df, on=match_cols + ["_dup"], how="left")
    if merged["_full_idx"].isna().any():
        # Fallback without _dup for any tie-order difference across day-chunk concatenation
        miss = merged["_full_idx"].isna()
        dedup_full = full_index_df.drop_duplicates(subset=match_cols)
        fb = samp_df.loc[miss, match_cols].merge(dedup_full[match_cols + ["_full_idx"]], on=match_cols, how="left")
        merged.loc[miss, "_full_idx"] = fb["_full_idx"].values
    n_ok = int(merged["_full_idx"].notna().sum())
    assert n_ok == len(samp_df), f"Row match incomplete: {n_ok}/{len(samp_df)}"
    return merged["_full_idx"].astype(np.int64).values


def build_all(seeds=(0, 1, 2, 3, 4), kinds=("compctx", "startctx", "unif"), streams_dir=None, reports_dir=None):
    streams_dir = (streams_dir or common.STREAMS).rstrip("/\\") + "/"
    reports_dir = (reports_dir or (common.ROOT + "exp/reports/")).rstrip("/\\") + "/"
    os.makedirs(reports_dir, exist_ok=True)

    full_path = streams_dir + "CIC17_full.parquet"
    assert os.path.exists(full_path), f"Missing {full_path}"
    print(f"Loading {full_path} ...", flush=True)
    full = pd.read_parquet(full_path)
    N = len(full)
    ctx_cols = [f"f_{90 + j}" for j in range(10)]
    t_ms, end_ms, src_id, dst_id, byts = extract_full_timing_and_bytes(full)

    if "compctx" in kinds or "startctx" in kinds:
        match_cols = ["t", "src", "dst", "fam"] + [f"f_{j}" for j in range(12)]
        full_idx_df = full[match_cols].copy()
        full_idx_df["_dup"] = full_idx_df.groupby(match_cols, sort=False).cumcount()
        full_idx_df["_full_idx"] = np.arange(N, dtype=np.int64)

        ctx_comp = completed_ctx_features(t_ms, end_ms, src_id, dst_id, byts) if "compctx" in kinds else None
        ctx_start = P_CTX.ctx_features(t_ms, src_id, dst_id, byts) if "startctx" in kinds else None

        for s in seeds:
            sfx = "" if s == 0 else f"_s{s}"
            in_path = streams_dir + f"CIC17{sfx}.parquet"
            if not os.path.exists(in_path):
                print(f"  [skip] {in_path} not present", flush=True)
                continue
            samp = pd.read_parquet(in_path)
            idx_map = match_seed_rows_to_full(samp, full_idx_df, match_cols)
            if ctx_comp is not None:
                out_c = samp.copy()
                out_c[ctx_cols] = ctx_comp[idx_map]
                p_c = streams_dir + f"CIC17_compctx{sfx}.parquet"
                out_c.to_parquet(p_c)
                print(f"  wrote {p_c} ({len(out_c)} rows)", flush=True)
            if ctx_start is not None:
                out_s = samp.copy()
                out_s[ctx_cols] = ctx_start[idx_map]
                p_s = streams_dir + f"CIC17_startctx{sfx}.parquet"
                out_s.to_parquet(p_s)
                print(f"  wrote {p_s} ({len(out_s)} rows)", flush=True)

    if "unif" in kinds:
        r_prob = TARGET_CIC17 / float(N)
        anc_cut = common.anchor_end("CIC17", full["t"].min())
        full_anc = full["t"].values < anc_cut
        full_stream_fams = sorted(set(full.loc[~full_anc, "fam"].values) - {"BENIGN"})
        audit = dict(
            source="CIC17_full.parquet",
            total_rows=int(N),
            target_rows=int(TARGET_CIC17),
            bernoulli_rate=float(r_prob),
            rare_family_floor=0,
            uses_labels_for_sampling=False,
            missing_family_policy=(
                "Primary macro_zero_day_recall averages over unseen families present in that seed's stream; "
                "post-hoc report additionally lists fixed-all-family macro recall with absent rare families "
                "tracked explicitly."
            ),
            full_counts=full["fam"].value_counts().to_dict(),
            full_stream_attack_counts=full.loc[~full_anc, "fam"].value_counts().to_dict(),
            seeds={},
        )
        for s in seeds:
            sfx = "" if s == 0 else f"_s{s}"
            rng = np.random.default_rng(s)
            keep = np.where(rng.random(N) < r_prob)[0]
            sub = full.iloc[keep].sort_values("t", kind="stable").reset_index(drop=True)
            p_u = streams_dir + f"CIC17_unif{sfx}.parquet"
            sub.to_parquet(p_u)
            s_anc = sub["t"].values < common.anchor_end("CIC17_unif", sub["t"].min())
            st_vc = sub.loc[~s_anc, "fam"].value_counts().to_dict()
            missing = [f for f in full_stream_fams if st_vc.get(f, 0) == 0]
            audit["seeds"][str(s)] = dict(
                rows=int(len(sub)),
                anchor_counts=sub.loc[s_anc, "fam"].value_counts().to_dict(),
                stream_counts=st_vc,
                absent_stream_families=missing,
            )
            print(f"  wrote {p_u} ({len(sub)} rows, absent_stream_families={missing})", flush=True)
        aud_path = reports_dir + "cic17_unif_audit.json"
        with open(aud_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        print(f"  wrote {aud_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="+", choices=("compctx", "startctx", "unif"), default=["compctx", "startctx", "unif"])
    args = ap.parse_args()
    build_all(seeds=args.seeds, kinds=args.only)
