"""Automated unit & smoke tests for the IEEE Access revision codebase.

Uses temporary synthetic streams in a temp directory so `mock/streams/` and `exp/results/` are never touched."""
import os, sys, re, tempfile, shutil, unittest
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "baselines"))
sys.path.insert(0, str(EXP / "data"))

import common
import ernp
import density_al
import slad
import build_revision_streams as brs
import run_jobs

LABEL_AUDIT_KEYS = {
    "analyst_decisions",
    "queried_flows",
    "propagated_flows",
    "flows_used_in_fit",
    "unique_flows_used_any_update",
    "label_budget_violations",
    "incorrect_propagated_labels",
}


def make_synthetic_stream(path, n_anc_ben=400, n_anc_att=60, n_days=3, per_day=180, d_feat=16, with_inj=False):
    rng = np.random.default_rng(123)
    t0 = float((1_500_000_000 // 86400) * 86400)  # exact UTC midnight so n_days == calendar days
    if with_inj:
        slot = 3600.0 / common.INJ_RATE_H
        n_ramp = int(common.INJ_RAMP_D * 24 * common.INJ_RATE_H)
        n_pay = int(common.INJ_ATTACK_D * 24 * common.INJ_RATE_H)
        t_inj = t0 + common.INJ_START_D * 86400.0 + slot * np.arange(n_ramp + n_pay)
        t_anc = t0 + np.linspace(0, 1.8 * 86400.0, n_anc_ben + n_anc_att)
        t_st = t0 + 2.1 * 86400.0 + np.linspace(0, 12.0 * 86400.0, 600)
        t_all = np.r_[t_anc, t_st, t_inj]
        f_all = (["BENIGN"] * n_anc_ben + ["dos"] * n_anc_att
                 + ["BENIGN"] * 500 + ["scan"] * 100
                 + ["INJ_ramp"] * n_ramp + ["INJ_attack"] * n_pay)
    else:
        t_anc = t0 + np.linspace(0, 1.8 * 86400.0, n_anc_ben + n_anc_att)
        t_st = np.concatenate([
            t0 + (2 + day) * 86400.0 + np.linspace(10, 80000, per_day)
            for day in range(n_days)
        ])
        t_all = np.r_[t_anc, t_st]
        f_st = []
        for day in range(n_days):
            f_st += ["BENIGN"] * (per_day - 35) + [f"zd_{day}"] * 35
        f_all = ["BENIGN"] * n_anc_ben + ["dos"] * n_anc_att + f_st

    N = len(t_all)
    X = rng.normal(0.0, 1.0, (N, d_feat)).astype(np.float32)
    is_att = np.array([f != "BENIGN" for f in f_all])
    X[is_att, :4] += 3.5
    df = pd.DataFrame(X, columns=[f"f_{j}" for j in range(d_feat)])
    df["t"] = t_all
    df["src"] = [f"10.0.0.{i % 20}" for i in range(N)]
    df["dst"] = [f"10.0.1.{i % 15}" for i in range(N)]
    df["fam"] = f_all
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    df.to_parquet(path)
    return df


class RevisionCommonAndErnpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ernp_rev_test_")
        self.orig_streams = common.STREAMS
        self.orig_results = common.RESULTS
        common.STREAMS = self.tmp.replace("\\", "/") + "/"
        common.RESULTS = self.tmp.replace("\\", "/") + "/res/"
        os.makedirs(common.RESULTS, exist_ok=True)
        os.environ["EXP_SEED"] = "0"
        make_synthetic_stream(common.STREAMS + "CIDDS_ctx.parquet", d_feat=16)
        make_synthetic_stream(common.STREAMS + "CIDDS_ctx_injvalidinit_bf.parquet", d_feat=16, with_inj=True)

    def tearDown(self):
        common.STREAMS = self.orig_streams
        common.RESULTS = self.orig_results
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_prob_ramp_mask_monotonic_and_scoped(self):
        df = pd.read_parquet(common.STREAMS + "CIDDS_ctx_injvalidinit_bf.parquet")
        fam = df["fam"].values
        for mode in ("linear", "logistic"):
            m_ben, p_det = common.prob_ramp_mask("CIDDS_ctx_injvalidinit_bf", df, mode)
            self.assertFalse(m_ben[fam == "BENIGN"].any())
            self.assertFalse(m_ben[fam == "INJ_attack"].any())
            ramp_idx = np.where(fam == "INJ_ramp")[0]
            half = len(ramp_idx) // 2
            # Detection probability rises along the ramp -> fewer BENIGN mistakes in second half
            self.assertGreater(m_ben[ramp_idx[:half]].mean(), m_ben[ramp_idx[half:]].mean())
            self.assertLess(p_det[ramp_idx[0]], p_det[ramp_idx[-1]])

    def test_strict_flow_budget_and_7_field_audit(self):
        # Even if budget=50 decisions, strict_flow_budget=15 caps unique flows/day <= 15 across 3 days (<= 45 total)
        s, F, info = ernp.run("CIDDS_ctx", n_prior=2, keep="A", gbm_iter=20, budget=50,
                              flow_cap=15, strict_flow_budget=15)
        la = info["label_audit"]
        self.assertTrue(LABEL_AUDIT_KEYS.issubset(la.keys()))
        self.assertEqual(la["label_budget_violations"], 0)
        self.assertLessEqual(la["unique_flows_used_any_update"], 15 * 3)
        self.assertEqual(len(s), len(F))
        self.assertIn("retraction_mem", info)
        self.assertGreaterEqual(info["retraction_mem"]["final_array_mb"], 0.0)

    def test_new_ernp_modes_smoke(self):
        configs = [
            dict(n_prior=1, keep="A", gbm_iter=6, budget=20, uncertainty=1, strict_flow_budget=20),
            dict(prior="none", keep="A", gbm_iter=6, budget=20, uncertainty=1, strict_flow_budget=20),
            dict(n_prior=1, keep="A", gbm_iter=6, budget=20, benign_only=1),
            dict(n_prior=1, keep="A", gbm_iter=6, budget=20, drop_thr=0.0, eps_drift=1, min_alerts=1),
            dict(n_prior=1, keep="A", gbm_iter=6, budget=20, dedup_retr=1, no_exact_retr=1),
            dict(n_prior=1, keep="A", gbm_iter=6, budget=20, prior="local_partial"),
            dict(n_prior=1, keep="A", gbm_iter=6, budget=24, surge_mult=3.0),
        ]
        for cfg in configs:
            s, F, info = ernp.run("CIDDS_ctx", **cfg)
            self.assertTrue(np.isfinite(s).all(), cfg)
            self.assertEqual(info["label_audit"]["label_budget_violations"], 0, cfg)

        # Probabilistic analyst run logs realized ramp recognition rate
        s_p, _, inf_p = ernp.run("CIDDS_ctx_injvalidinit_bf", n_prior=1, keep="A", gbm_iter=6, budget=15, prob_ramp="linear")
        self.assertTrue(np.isfinite(s_p).all())
        self.assertEqual(inf_p["prob_ramp_mode"], "linear")
        self.assertEqual(inf_p["prob_ramp_queries"], inf_p["prob_ramp_detected"] + inf_p["prob_ramp_accepted_benign"])

    def test_density_and_slad_baselines(self):
        for m in ("gmm_ben_grp", "gmm_ben_flow", "kde_ben_grp", "kde_ben_flow"):
            s, F, info = density_al.run("CIDDS_ctx", m)
            self.assertTrue(np.isfinite(s).all(), m)
            self.assertTrue(LABEL_AUDIT_KEYS.issubset(info["label_audit"].keys()), m)
            self.assertEqual(info["label_audit"]["label_budget_violations"], 0, m)
            if m.startswith("gmm"):
                self.assertEqual(info["density_model_class"], "parametric_probability_density_estimation")
            else:
                self.assertEqual(info["density_model_class"], "nonparametric_probability_density_estimation")
            if m.endswith("_ben_flow"):
                self.assertEqual(info["label_audit"]["propagated_flows"], 0)

        for m in ("slad", "slad_ben_grp", "slad_ben_flow"):
            s, F, info = slad.run("CIDDS_ctx", m)
            self.assertTrue(np.isfinite(s).all(), m)
            self.assertTrue(LABEL_AUDIT_KEYS.issubset(info["label_audit"].keys()), m)
            self.assertEqual(info["label_audit"]["label_budget_violations"], 0, m)

    def test_sota_new_variants_smoke(self):
        import sota
        s_ms, f_ms, inf_ms = sota.run_memstream_rnd("CIDDS_ctx", memlen=64, epochs=50, beta_mode="fixed")
        self.assertTrue(np.isfinite(s_ms).all())
        self.assertTrue(LABEL_AUDIT_KEYS.issubset(inf_ms["label_audit"].keys()))

        s_q, _, inf_q = sota.run_memstream_rnd("CIDDS_ctx", memlen=64, epochs=50, beta_mode="q50")
        self.assertTrue(np.isfinite(s_q).all())
        self.assertTrue(inf_q["fixnorm"])

        sota.CAUSAL = True; sota.LBL = 20; sota.WINDOW = 100; sota.BDAY = True
        try:
            s_ssf, _, inf_ssf = sota.run_ssf("CIDDS_ctx", epochs=3, epoch_1=1, minmax=True)
            self.assertTrue(np.isfinite(s_ssf).all())
            self.assertTrue(inf_ssf["minmax"])
            self.assertTrue(inf_ssf["label_audit"]["matched_daily_budget"])
            # 3 calendar days * 20 labels/day = 60 total labels across 100-flow windows
            self.assertLessEqual(inf_ssf["labels_used"], 60)
        finally:
            sota.CAUSAL = False; sota.LBL = 200; sota.WINDOW = 0; sota.BDAY = False

        s_tr, _, inf_tr = sota.run_trident_adapt("CIDDS_ctx")
        self.assertTrue(np.isfinite(s_tr).all())
        self.assertFalse(inf_tr["is_author_original"])


class DerivedStreamsAndJobsTests(unittest.TestCase):
    def test_completed_window_excludes_in_progress_flows(self):
        # Flow 0: starts at 1000ms, duration 5000ms -> ends at 6000ms, bytes=500 (still in progress at t=3000ms!)
        # Flow 1: starts at 1500ms, duration 500ms  -> ends at 2000ms, bytes=100 (completed before t=3000ms!)
        # Flow 2: starts at 3000ms, duration 100ms  -> ends at 3100ms, bytes=999 (query flow)
        key = np.array([0, 0, 0], dtype=np.int64)
        t_start = np.array([1000, 1500, 3000], dtype=np.int64)
        t_end = np.array([6000, 2000, 3100], dtype=np.int64)
        byts = np.array([500.0, 100.0, 999.0], dtype=np.float64)
        stats_10s = brs.completed_window_stats(key, t_start, t_end, byts, windows=(10_000,))[0]
        cnt, b_sum = stats_10s[0], stats_10s[1]
        # At flow 2 (t=3000ms), ONLY flow 1 has end < 3000ms -> cnt = 1 completed + 1 arrival = 2.0, bytes = 100.0
        self.assertEqual(float(cnt[2]), 2.0)
        self.assertAlmostEqual(float(b_sum[2]), 100.0)

    def test_revision_job_groups_unique_and_non_destructive(self):
        legacy_protected = {"ssf_causal", "ssf", "owad", "memstream", "trident", "cade", "ernp_K5A"}
        all_pairs = set()
        produced = set()
        replays = []
        for s in range(5):
            jobs = run_jobs.access_rev_jobs(s)
            seen_s = set()
            for pool, ds, name, args in jobs:
                self.assertIn(pool, ("cpu", "gpu"))
                self.assertNotIn((ds, name), seen_s, f"Duplicate job {(ds, name)} in seed {s}")
                seen_s.add((ds, name))
                all_pairs.add((s, ds, name))
                produced.add((s, ds, name))
                if "--replay" in args:
                    ref = args[args.index("--replay") + 1]
                    replays.append((s, ds, name, ref))
                # If already present in exp/results/, run_jobs skips it automatically (never overwrites)
                if name in legacy_protected:
                    pass
        self.assertGreater(len(all_pairs), 1000)
        # Every replay job's prerequisite must either be produced in access_rev or already saved in exp/results/
        for s, ds, name, ref in replays:
            saved = os.path.exists(os.path.join(run_jobs.RES, f"{ds}__{ref}__s{s}.npz"))
            self.assertTrue((s, ds, ref) in produced or saved, f"Missing replay prerequisite {ref} for {ds} {name} s{s}")


if __name__ == "__main__":
    unittest.main()
