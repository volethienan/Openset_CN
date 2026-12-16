"""Lossless NPZ compression, manifest hashing, and batched Git sync utility for `exp/results/`.

Usage on the experiment server (from repository root):
  1. Dry-run summary (inspect counts and sizes without modifying Git):
       python exp/pack_headline_npz.py --dry-run

  2. Full server sync (rebuilds `exp/reports/access_rev/` CSVs preserving native distance diagnostics,
     losslessly compresses untracked `.npz` outputs with bit-exact verification, commits & pushes
     core benchmark/table `.npz` files in <=450 MB batches, packs remaining large-scale sweep `.npz`
     files into `../openset_cn_secondary_npz_bundles/*.tar` for Zenodo/Release upload, updates
     `revision_result_hashes.json`, and pushes final reports):
       python exp/pack_headline_npz.py --run-reports --commit-and-push
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import zipfile
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EXP_DIR)
RES_DIR = os.path.join(EXP_DIR, "results")
REV_DIR = os.path.join(EXP_DIR, "reports", "access_rev")

MAIN7 = ("CIDDS_ctx", "ToN_ctx", "CIC17", "CIC18", "CTU13", "SIMARGL", "APPRAISE")

# Core methods backing Main Tables 4-10, Figures 2-9, and Supplementary Tables S2-S8
CORE_METHODS = {
    # Proposed method & matched per-flow / capped controls
    "ernp_K5A", "ernp_K5", "ernp_uncert_K5A", "abl_evid_rep_K5A",
    "ernp_B25_S200_K5A", "ernp_F200_K5A", "ernp_topal_K5A", "ernp_benonly_K5A",
    "ernp_B0_K5A", "ernp_B25_K5A", "abl_evid_rep_B25_K5A",
    # Component & mechanism ablations (Table 9, Table 10b, temporal validation candidates)
    "abl_prior_none_K5A", "abl_retr_none_K5A", "abl_retr_hard_K5A",
    "abl_prior_scarf_K5A", "abl_prior_uniform_K5A", "abl_prior_marginal_K5A",
    "abl_feat_flow_K5A", "abl_self_K5A",
    "rpl_prior_none_K5A", "rpl_retr_none_K5A",
    "abl_prior_none_B25_K5A", "abl_retr_none_B25_K5A",
    "rpl_prior_none_B25_K5A", "rpl_retr_none_B25_K5A",
    "ernp_analytic_K5A", "ernp_dedup_K5A", "ernp_noexact_K5A", "ernp_min1_K5A",
    "ernp_epsdrift_K5A", "ernp_win10k_K5A", "ernp_surge_K5A", "ernp_P4_K5A",
    "sens_K1_A", "sens_K3_A", "sens_eps0.5_K5A",
    # Active learning, density, and scale-learning comparators
    "gbm_al_uncert",
    "kde_ben_grp", "kde_ben_flow", "kde_static", "kde05_ben_grp", "kde20_ben_grp",
    "gmm_ben_grp", "gmm_ben_flow", "gmm_static", "gmm8_ben_grp", "gmm32_ben_grp", "gmmdiag_ben_grp",
    "slad", "slad_c10", "slad_c40", "slad_h64", "slad_h256", "slad_ben_grp", "slad_ben_flow",
    # Recent NIDS & classical baselines
    "ssf_causal", "ssf_causal_mm", "ssf_causal_mm_E50",
    "ssf_causal_mm_W20000_Bday", "ssf_causal_mm_W20000", "ssf_causal_W20000",
    "ssf_causal_mm_G", "ssf_causal_G", "ssf_causal_P4", "ssf_causal_mm_P4",
    "owad", "owad_lr4", "owad_lr3", "owad_lr3_P4",
    "memstream", "memstream_fn", "memstream_rnd", "memstream_rnd_q50", "memstream_rnd_q90",
    "cade", "cade_t1",
    "trident", "trident_t1", "trident_adapt",
    "knn", "ae_static", "iforest",
}

RQ2_CORE_METHODS = {
    "ernp_K5A", "abl_evid_rep_K5A", "ernp_uncert_K5A", "ernp_B25_S200_K5A", "ernp_B25_K5A",
    "gbm_al_uncert", "abl_prior_none_K5A", "abl_retr_none_K5A", "ernp_B0_K5A", "abl_self_K5A",
    "ssf_causal_mm", "ssf_causal", "memstream_rnd", "owad_lr3", "cade_t1", "trident",
    "kde_ben_grp", "gmm_ben_grp", "slad_ben_grp", "slad",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_compressed_npz(path: str) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return all(info.compress_type == zipfile.ZIP_DEFLATED for info in zf.infolist())
    except Exception:
        return False


def compress_npz_lossless(path: str) -> tuple[int, int]:
    """Re-save uncompressed `.npz` using `np.savez_compressed` and verify bit-exact equality before atomic swap."""
    old_sz = os.path.getsize(path)
    if is_compressed_npz(path):
        return old_sz, old_sz
    with np.load(path) as orig:
        arrays = {k: orig[k] for k in orig.files}
    tmp_path = path + ".tmp_comp.npz"
    np.savez_compressed(tmp_path, **arrays)
    with np.load(tmp_path) as chk:
        if set(chk.files) != set(arrays.keys()):
            os.remove(tmp_path)
            raise RuntimeError(f"Key mismatch after compressing {path}")
        for k, arr in arrays.items():
            c_arr = chk[k]
            if arr.dtype != c_arr.dtype or arr.shape != c_arr.shape:
                os.remove(tmp_path)
                raise RuntimeError(f"Shape/dtype mismatch for {k} in {path}")
            eq = np.array_equal(arr, c_arr, equal_nan=True) if np.issubdtype(arr.dtype, np.floating) else np.array_equal(arr, c_arr)
            if not eq:
                os.remove(tmp_path)
                raise RuntimeError(f"Bit-exact verification failed for {k} in {path}")
    os.replace(tmp_path, path)
    return old_sz, os.path.getsize(path)


def is_core_git_npz(fname: str) -> bool:
    """Selects core benchmark, realism, and poisoning `.npz` files committed directly to Git."""
    if not fname.endswith(".npz"):
        return False
    parts = fname[:-4].split("__")
    if len(parts) != 3:
        return False
    stream, method, _ = parts
    if stream.startswith(("CIC17_full", "CIC18_x10")):
        return False
    if "_injvalid" in stream or "_injcamo" in stream:
        base_m = method
        for sfx in ("_R50", "_R100", "_PLin", "_PLog"):
            if base_m.endswith(sfx):
                base_m = base_m[: -len(sfx)]
                break
        return base_m in RQ2_CORE_METHODS
    if any(stream == p or stream.startswith(p + "_s") for p in ("CIC17_compctx", "CIC17_unif", "SIMARGL_all")):
        return method in CORE_METHODS
    if any(stream == d or stream.startswith(d + "_s") for d in MAIN7):
        return method in CORE_METHODS
    return False


def git_tracked_results() -> set[str]:
    out = subprocess.check_output(["git", "ls-files", "exp/results"], cwd=ROOT, text=True)
    return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}


def run_cmd(cmd: list[str]):
    print(">>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def rebuild_manifest(tracked_after: set[str], bundle_map: dict[str, str]):
    entries = []
    for fn in sorted(os.listdir(RES_DIR)):
        if not (fn.endswith(".json") or fn.endswith(".npz")):
            continue
        rel = f"exp/results/{fn}"
        full = os.path.join(RES_DIR, fn)
        if not os.path.isfile(full):
            continue
        loc = "git" if rel in tracked_after else bundle_map.get(rel, "local_untracked")
        entries.append(
            dict(
                file=rel,
                bytes=os.path.getsize(full),
                sha256=sha256_file(full),
                storage=loc,
            )
        )
    out_path = os.path.join(REV_DIR, "revision_result_hashes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    print(f"Wrote {out_path}: {len(entries)} entries (in git: {sum(e['storage']=='git' for e in entries)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Inspect file classification and sizes only.")
    ap.add_argument("--compress-only", action="store_true", help="Losslessly compress untracked NPZ files only.")
    ap.add_argument("--run-reports", action="store_true", help="Run access_rev_report.py --skip-distance and figure_data_v1.py first.")
    ap.add_argument("--commit-and-push", action="store_true", help="Commit & push core NPZs in batches + pack secondary tarballs + push updated reports.")
    ap.add_argument("--batch-mb", type=int, default=450, help="Max MB per Git commit/push batch (default: 450 MB).")
    args = ap.parse_args()

    if args.run_reports and not args.dry_run:
        run_cmd([sys.executable, "exp/access_rev_report.py", "--skip-distance"])
        run_cmd([sys.executable, "exp/figure_data_v1.py"])

    tracked = git_tracked_results()
    all_npz = sorted(fn for fn in os.listdir(RES_DIR) if fn.endswith(".npz"))
    untracked_npz = [fn for fn in all_npz if f"exp/results/{fn}" not in tracked]

    core_untracked = [fn for fn in untracked_npz if is_core_git_npz(fn)]
    sec_untracked = [fn for fn in untracked_npz if not is_core_git_npz(fn)]

    raw_core_mb = sum(os.path.getsize(os.path.join(RES_DIR, fn)) for fn in core_untracked) / (2 ** 20)
    raw_sec_mb = sum(os.path.getsize(os.path.join(RES_DIR, fn)) for fn in sec_untracked) / (2 ** 20)
    print(f"Tracked in Git already : {len(tracked)} files")
    print(f"Untracked core NPZs    : {len(core_untracked)} files ({raw_core_mb:.1f} MB current on disk)")
    print(f"Untracked secondary NPZ: {len(sec_untracked)} files ({raw_sec_mb:.1f} MB current on disk)")

    if args.dry_run:
        return

    # Losslessly compress all untracked NPZ files (never touching already-tracked Git blobs)
    if untracked_npz:
        print(f"Compressing {len(untracked_npz)} untracked NPZ files losslessly with bit-exact verification ...", flush=True)
        before_b, after_b = 0, 0
        for i, fn in enumerate(untracked_npz, 1):
            b0, b1 = compress_npz_lossless(os.path.join(RES_DIR, fn))
            before_b += b0
            after_b += b1
            if i % 250 == 0 or i == len(untracked_npz):
                print(f"  [{i}/{len(untracked_npz)}] {before_b/2**20:.1f} MB -> {after_b/2**20:.1f} MB", flush=True)

    if args.compress_only:
        return

    if not args.commit_and_push:
        print("Pass --commit-and-push to batch-commit core NPZs, build secondary tarballs, and push reports.")
        return

    # 1. Stage any untracked JSON summaries in exp/results/ first
    untracked_json = [
        f"exp/results/{fn}"
        for fn in sorted(os.listdir(RES_DIR))
        if fn.endswith(".json") and f"exp/results/{fn}" not in tracked
    ]
    if untracked_json:
        for i in range(0, len(untracked_json), 500):
            run_cmd(["git", "add"] + untracked_json[i : i + 500])
        run_cmd(["git", "commit", "-m", f"Add {len(untracked_json)} per-run JSON summaries"])
        run_cmd(["git", "push", "origin", "main"])

    # 2. Batch-commit and push core NPZ files (each batch <= args.batch_mb MB)
    max_batch_bytes = args.batch_mb * (2 ** 20)
    batches: list[list[str]] = []
    cur_batch: list[str] = []
    cur_bytes = 0
    for fn in core_untracked:
        rel = f"exp/results/{fn}"
        sz = os.path.getsize(os.path.join(RES_DIR, fn))
        if cur_batch and cur_bytes + sz > max_batch_bytes:
            batches.append(cur_batch)
            cur_batch, cur_bytes = [], 0
        cur_batch.append(rel)
        cur_bytes += sz
    if cur_batch:
        batches.append(cur_batch)

    for bi, batch in enumerate(batches, 1):
        b_mb = sum(os.path.getsize(os.path.join(ROOT, p)) for p in batch) / (2 ** 20)
        print(f"Committing & pushing core NPZ batch {bi}/{len(batches)} ({len(batch)} files, {b_mb:.1f} MB) ...", flush=True)
        for j in range(0, len(batch), 250):
            run_cmd(["git", "add"] + batch[j : j + 250])
        run_cmd(["git", "commit", "-m", f"Add compressed core evaluation NPZ outputs (batch {bi}/{len(batches)})"])
        run_cmd(["git", "push", "origin", "main"])

    # 3. Pack remaining secondary sweep NPZ files into <=1.75 GB tar archives outside the repo
    bundle_dir = os.path.join(os.path.dirname(ROOT), "openset_cn_secondary_npz_bundles")
    bundle_map: dict[str, str] = {}
    if sec_untracked:
        os.makedirs(bundle_dir, exist_ok=True)
        max_tar_bytes = int(1750 * (2 ** 20))
        part_idx = 1
        cur_tar = None
        cur_tar_name = ""
        cur_tar_bytes = 0
        try:
            for fn in sec_untracked:
                full = os.path.join(RES_DIR, fn)
                rel = f"exp/results/{fn}"
                sz = os.path.getsize(full)
                if cur_tar is None or (cur_tar_bytes > 0 and cur_tar_bytes + sz > max_tar_bytes):
                    if cur_tar is not None:
                        cur_tar.close()
                    cur_tar_name = f"rev1_secondary_npz_part{part_idx}.tar"
                    cur_tar = tarfile.open(os.path.join(bundle_dir, cur_tar_name), "w")
                    part_idx += 1
                    cur_tar_bytes = 0
                cur_tar.add(full, arcname=rel)
                cur_tar_bytes += sz
                bundle_map[rel] = cur_tar_name
        finally:
            if cur_tar is not None:
                cur_tar.close()
        print(f"Packed {len(sec_untracked)} secondary NPZ files into {bundle_dir}", flush=True)

    # 4. Rebuild manifest with updated post-compression sizes, SHA-256 hashes, and storage tags, then push reports
    tracked_after = git_tracked_results()
    rebuild_manifest(tracked_after, bundle_map)
    run_cmd(["git", "add", "exp/reports/access_rev"])
    status_out = subprocess.check_output(["git", "status", "--porcelain", "exp/reports/access_rev"], cwd=ROOT, text=True).strip()
    if status_out:
        run_cmd(["git", "commit", "-m", "Update aggregated evaluation reports and SHA-256 artifact manifest"])
        run_cmd(["git", "push", "origin", "main"])
    print("SERVER SYNC COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
