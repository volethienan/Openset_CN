"""Confirmed-benign-only probability density estimation baselines with active analyst triage (R1-Major 5, R2-M2).

Explicitly distinguishes true probability density estimators (Critique II.5):
  * GMM (`gmm_*`): Parametric probability density estimation (full/diagonal Gaussian Mixture Model, score = -log p(x)).
  * KDE (`kde_*`): Non-parametric probability density estimation (Parzen-Rosenblatt Gaussian KDE, score = -log p(x)).

Protocol (matched to ERNP & SOTA causal protocol):
  * Initial fit on anchor BENIGN reference flows P_0 only (zero attack flows used).
  * Alert threshold tau fixed at 1% FPR on anchor BENIGN holdout flows (never recalibrated on stream benign).
  * Online predict-then-update per period at budget B (default 200/day):
      - `*_ben_grp`: clusters period alerts (s > tau) into <= B mini-batch k-means groups, queries 1 centroid
        representative per group; ONLY groups whose representative is answered BENIGN enter P_t (attack answers ignored).
      - `*_ben_flow`: queries <= B individual flows closest to decision boundary |s - tau| (0 propagation, strict
        per-flow budget <= B flows/day); ONLY flows answered BENIGN enter P_t.
      - `*_static`: no online updates (0 online labels).

Usage: EXP_SEED=s python baselines/density_al.py DS METHOD
"""
import sys, os, re, time, math
try:
    # Import torch BEFORE numpy/pandas/pyarrow/sklearn on Linux to avoid glibc static TLS block exhaustion
    import torch as _TORCH_MOD
except Exception:
    _TORCH_MOD = None
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (load, calib_upper, save, seed, stream_periods, period_budget,
                    naive_ramp_mask, prob_ramp_mask, make_label_audit)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import MiniBatchKMeans

N_POS_MAX = 40000
N_KDE_MAX = 16384


def parse_method(method):
    prob_mode = ""
    m_work = method
    if m_work.endswith("_PLin"): prob_mode = "linear"; m_work = m_work[:-5]
    elif m_work.endswith("_PLog"): prob_mode = "logistic"; m_work = m_work[:-5]
    mm = re.fullmatch(
        r"(gmm(?:8|16|32|diag)?|kde(?:05|10|20)?)_(ben_grp|ben_flow|static)"
        r"(?:_P(\d+))?(?:_B(\d+))?(?:_N(\d+))?(?:_D(\d+))?(?:_R(\d+))?",
        m_work,
    )
    if not mm:
        raise ValueError(f"Unrecognised density_al method: {method}")
    head, chan, p_h, b_n, n_pct, d_n, r_pct = mm.groups()
    cfg = dict(
        family="gmm" if head.startswith("gmm") else "kde",
        channel=chan,
        n_comp=8 if head == "gmm8" else (32 if head == "gmm32" else 16),
        cov_type="diag" if head == "gmmdiag" else "full",
        h_mult=0.5 if head == "kde05" else (2.0 if head == "kde20" else 1.0),
        period=int(p_h) if p_h else 24,
        budget=0 if chan == "static" else (int(b_n) if b_n else 200),
        noise=(int(n_pct) / 100.0) if n_pct else 0.0,
        delay=int(d_n) if d_n else 0,
        naive_ramp=(int(r_pct) / 100.0) if r_pct else 0.0,
        prob_ramp=prob_mode,
    )
    return cfg


class ParametricGMM:
    density_class = "parametric_probability_density_estimation"

    def __init__(self, n_comp=16, cov_type="full", rseed=0):
        self.n_comp = n_comp
        self.cov_type = cov_type
        self.rseed = rseed
        self.gmm = None

    def fit(self, P):
        sub = P if len(P) <= 25000 else P[np.random.default_rng(self.rseed).choice(len(P), 25000, replace=False)]
        nc = min(self.n_comp, max(1, len(sub) // 20))
        reg = 1e-2 if self.cov_type == "full" else 1e-3
        self.gmm = GaussianMixture(
            n_components=nc, covariance_type=self.cov_type, reg_covar=reg,
            max_iter=120, n_init=1, random_state=self.rseed,
        ).fit(sub.astype(np.float64))
        return self

    def score(self, Z):
        out = []
        for i in range(0, len(Z), 32768):
            out.append(-self.gmm.score_samples(Z[i:i + 32768].astype(np.float64)))
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0, np.float64)


class NonParametricKDE:
    density_class = "nonparametric_probability_density_estimation"

    def __init__(self, h_mult=1.0, rseed=0):
        self.h_mult = h_mult
        self.rseed = rseed
        self.h = None
        self.ref = None
        self._torch = _TORCH_MOD
        self._dev = (_TORCH_MOD.device("cuda:0" if _TORCH_MOD.cuda.is_available() else "cpu")
                     if _TORCH_MOD is not None else None)

    def fit(self, P):
        rng = np.random.default_rng(self.rseed)
        self.ref = (P if len(P) <= N_KDE_MAX else P[rng.choice(len(P), N_KDE_MAX, replace=False)]).astype(np.float32)
        if self.h is None:
            kn = min(11, len(self.ref))
            sub = self.ref[:min(4000, len(self.ref))]
            dists = NearestNeighbors(n_neighbors=kn).fit(self.ref).kneighbors(sub)[0][:, -1]
            self.h = max(self.h_mult * float(np.median(dists)), 1e-2)
        return self

    def score(self, Z):
        if not len(Z):
            return np.zeros(0, np.float64)
        d = Z.shape[1]
        norm_c = math.log(len(self.ref)) + 0.5 * d * math.log(2.0 * math.pi * self.h * self.h)
        inv_2h2 = 1.0 / (2.0 * self.h * self.h)
        if self._torch is not None:
            th = self._torch
            with th.no_grad():
                rt = th.tensor(self.ref, dtype=th.float32, device=self._dev)
                r_norm = (rt * rt).sum(1)[None, :]
                bs = 4096 if self._dev.type == "cuda" else 1024
                out = []
                for i in range(0, len(Z), bs):
                    zb = th.tensor(Z[i:i + bs], dtype=th.float32, device=self._dev)
                    d2 = th.clamp((zb * zb).sum(1)[:, None] + r_norm - 2.0 * (zb @ rt.T), min=0.0)
                    nll = -th.logsumexp(-d2 * inv_2h2, dim=1) + norm_c
                    out.append(nll.cpu().numpy())
                return np.concatenate(out).astype(np.float64)
        from scipy.special import logsumexp
        r_norm = (self.ref ** 2).sum(1)[None, :]
        out = []
        for i in range(0, len(Z), 1024):
            zb = Z[i:i + 1024].astype(np.float32)
            d2 = np.maximum((zb ** 2).sum(1)[:, None] + r_norm - 2.0 * (zb @ self.ref.T), 0.0)
            out.append(-logsumexp(-d2 * inv_2h2, axis=1) + norm_c)
        return np.concatenate(out).astype(np.float64)


def run(ds, method):
    c = parse_method(method)
    df, X, src, dst, tr, ho, s_idx, anc = load(ds); fam = df["fam"].values
    naive = naive_ramp_mask(ds, df, c["naive_ramp"])
    pr_ben, _ = prob_ramp_mask(ds, df, c["prob_ramp"])
    rng = np.random.default_rng(seed())
    nrng = np.random.default_rng(10_000 + seed())
    wrng = np.random.default_rng(30_000 + seed())

    P = X[rng.choice(tr, min(N_POS_MAX, len(tr)), replace=False)]
    nP0 = len(P)

    def fit_window():
        if len(P) <= 2 * N_POS_MAX:
            return P
        on = P[nP0:]
        return np.vstack([P[:nP0], on[np.sort(wrng.choice(len(on), 2 * N_POS_MAX - nP0, replace=False))]])

    mdl = (ParametricGMM(c["n_comp"], c["cov_type"], seed())
           if c["family"] == "gmm" else NonParametricKDE(c["h_mult"], seed()))
    t_fit, t_score, n_scored = [], 0.0, 0
    t0 = time.time(); mdl.fit(P); t_fit.append(time.time() - t0)
    tau = calib_upper(mdl.score(X[ho]))

    day = stream_periods(df, s_idx, c["period"])
    order = list(dict.fromkeys(day))
    s = np.zeros(len(s_idx)); F = np.zeros(len(s_idx), bool)
    n_lab, n_queried, n_prop, n_flow, n_bad_prop, n_viol = 0, 0, 0, 0, 0, 0
    n_naive, n_prob_q, n_prob_det, n_prob_ben = 0, 0, 0, 0
    unique_any = set()
    pend = []

    for i_d, d in enumerate(order):
        idx = np.where(day == d)[0]
        t0 = time.time(); s[idx] = mdl.score(X[s_idx[idx]]); t_score += time.time() - t0; n_scored += len(idx)
        F[idx] = s[idx] > tau
        if c["budget"] <= 0:
            continue
        Bk = period_budget(d, c["period"], c["budget"])
        addP, idxP = [], []
        per_dec = 0

        if c["channel"] == "ben_flow":
            pool_g = s_idx[idx]
            ku = min(Bk, len(pool_g)) if Bk > 0 else 0
            ord_u = np.argsort(np.abs(s[idx] - tau), kind="stable")[:ku] if ku > 0 else []
            for u in ord_u:
                rep = int(pool_g[u])
                n_lab += 1; n_queried += 1; per_dec += 1
                if fam[rep] == "INJ_ramp" and c["prob_ramp"]:
                    n_prob_q += 1; pb = bool(pr_ben[rep]); n_prob_ben += int(pb); n_prob_det += int(not pb)
                is_ben = (fam[rep] == "BENIGN") or bool(naive[rep]) or bool(pr_ben[rep])
                n_naive += int(bool(naive[rep]))
                if c["noise"] > 0 and nrng.random() < c["noise"]:
                    is_ben = not is_ben
                if is_ben:
                    sel = np.array([rep], dtype=np.int64)
                    addP.append(X[sel]); idxP.append(sel); n_flow += 1
        elif c["channel"] == "ben_grp":
            al = s_idx[idx][F[idx]]
            if len(al) >= 2 and Bk > 0:
                k = min(Bk, len(al))
                km = MiniBatchKMeans(k, random_state=seed(), n_init=3).fit(X[al])
                for cl in range(k):
                    mem = al[km.labels_ == cl]
                    if not len(mem):
                        continue
                    rep = int(mem[np.argmin(np.linalg.norm(X[mem] - km.cluster_centers_[cl], axis=1))])
                    n_lab += 1; n_queried += 1; per_dec += 1
                    if fam[rep] == "INJ_ramp" and c["prob_ramp"]:
                        n_prob_q += 1; pb = bool(pr_ben[rep]); n_prob_ben += int(pb); n_prob_det += int(not pb)
                    is_ben = (fam[rep] == "BENIGN") or bool(naive[rep]) or bool(pr_ben[rep])
                    n_naive += int(bool(naive[rep]))
                    if c["noise"] > 0 and nrng.random() < c["noise"]:
                        is_ben = not is_ben
                    if is_ben:
                        non_rep = mem[mem != rep]
                        n_prop += int(len(non_rep))
                        if len(non_rep):
                            n_bad_prop += int((fam[non_rep] != "BENIGN").sum())
                        addP.append(X[mem]); idxP.append(mem); n_flow += len(mem)

        if c["delay"]:
            pend.append((i_d + c["delay"], addP, idxP))
            rel = [q for q in pend if q[0] <= i_d]; pend = [q for q in pend if q[0] > i_d]
            addP = [g for q in rel for g in q[1]]
            idxP = [g for q in rel for g in q[2]]

        per_u = set()
        for arr in idxP:
            per_u.update(int(x) for x in arr)
        unique_any.update(per_u)
        if c["channel"] == "ben_flow" and (len(per_u) > Bk or per_dec > Bk):
            n_viol += 1
        elif c["channel"] == "ben_grp" and per_dec > Bk:
            n_viol += 1

        if addP:
            P = np.vstack([P] + addP)
            t0 = time.time(); mdl.fit(fit_window()); t_fit.append(time.time() - t0)

    la = make_label_audit(
        analyst_decisions=n_lab,
        queried_flows=n_queried,
        propagated_flows=n_prop,
        flows_used_in_fit=n_flow,
        unique_flows_used_any_update=len(unique_any),
        label_budget_violations=n_viol,
        incorrect_propagated_labels=n_bad_prop,
        recalibrated_tau_flows=0,
    )
    info = dict(
        cfg=c,
        density_model_class=mdl.density_class,
        tau=float(tau),
        bandwidth=(float(mdl.h) if hasattr(mdl, "h") and mdl.h is not None else None),
        labels_used=n_lab,
        flows_in_evidence=n_flow,
        naive_ramp_answers=int(n_naive),
        prob_ramp_mode=c["prob_ramp"] or "none",
        prob_ramp_queries=int(n_prob_q),
        prob_ramp_detected=int(n_prob_det),
        prob_ramp_accepted_benign=int(n_prob_ben),
        actual_ramp_detect_rate=(float(n_prob_det / n_prob_q) if n_prob_q else None),
        label_audit=la,
        timing=dict(
            init_s=float(t_fit[0]),
            fit_mean_s=float(np.mean(t_fit)),
            fit_max_s=float(np.max(t_fit)),
            online_fit_mean_s=float(np.mean(t_fit[1:])) if len(t_fit) > 1 else 0.0,
            n_refits=int(len(t_fit) - 1),
            score_flows_per_s=n_scored / max(t_score, 1e-9),
            score_us_per_flow=1e6 * t_score / max(n_scored, 1),
        ),
    )
    return s, F, info


if __name__ == "__main__":
    t0 = time.time()
    ds_arg, m_arg = sys.argv[1], sys.argv[2]
    sc, fl, inf = run(ds_arg, m_arg)
    inf["seconds"] = round(time.time() - t0)
    save(ds_arg, m_arg, sc, fl, inf)
