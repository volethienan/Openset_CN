"""Extended ablations, matched flow-budget controls, and rapid-drift mitigations for ERNP.

IMPORTANT: `exp/ernp.py` (the reference ERNP K5A algorithm) is kept 100% byte-for-byte unchanged from Zenodo v1.0.1.
This module subclasses `ernp.ERNP` for extended ablation, sensitivity, active-learning, and per-flow budget-cap
controls (`rev_p1`..`rev_p4` and `benchmark_all.py`). When invoked with standard K5A arguments (`--n_prior 5 --keep A`),
`ernp_rev.run` produces bit-for-bit identical scores and alerts to `ernp.run` (verified in
`exp/tests/test_access_revision.py`).
"""
import os, sys, time, math, pickle, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (load, calib_upper, stream_days, stream_periods, period_budget, save, seed,
                    N_CTX, ROOT, naive_ramp_mask, prob_ramp_mask, make_label_audit)
from ernp import ERNP, DEFAULTS as BASE_DEFAULTS, _mlp_fit, _mlp_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import MiniBatchKMeans

DEFAULTS = dict(
    BASE_DEFAULTS,
    prob_ramp="",               # RQ2 probabilistic ramp analyst model ("", "linear", "logistic")
    strict_flow_budget=0,       # RQ1/RQ3: hard per-period cap on unique flows used in ANY update
    strict_flow_mode="even",    # "even": cap per cluster (with --budget 25 --flow_cap 200); "seq": largest-cluster triage stopping at strict_flow_budget
    uncertainty=0,              # RQ1: per-flow margin uncertainty active learning (|s - tau|, no k-means)
    perflow_alert=0,            # RQ1: per-flow top-B alert labeling (highest s > tau, no k-means, 0 propagation)
    benign_only=0,              # RQ1/RQ4: confirmed-benign-only ERNP (A_t = empty throughout)
    drop_thr=1e-3,              # RQ5: weight threshold for dropping retracted prior samples (<= 0 keeps all samples)
    eps_drift=0,                # RQ5: recompute eps on current benign fit window each refit
    min_alerts=2,               # Section IV-D: minimum alerts in a period to form triage groups (1 allows singleton)
    dedup_retr=0,               # RQ4/RQ5: deduplicate E_t rows when extending m.conf
    no_exact_retr=0,            # RQ4: ignore d=0 exact-duplicate matches when computing retraction
    surge_mult=0.0,             # RQ5: intra-day 6h alert-surge sub-triage within fixed daily budget B
)


class ERNPRev(ERNP):
    def sample_prior(self, P):
        if self.c["prior"] == "local_partial":  # cluster-local feature swap within benign modes
            n = int(self.c["prior_mass"] * len(P))
            if n == 0:
                return np.zeros((0, P.shape[1]), P.dtype)
            rng = self.rng
            kc = min(16, max(1, len(P) // 64))
            lbl = MiniBatchKMeans(kc, random_state=seed(), n_init=3).fit(P).labels_
            pick = rng.choice(len(P), n)
            base = P[pick]
            donor = base.copy()
            for cl in range(kc):
                m_cl = np.where(lbl[pick] == cl)[0]
                pool = np.where(lbl == cl)[0]
                if len(m_cl) and len(pool):
                    donor[m_cl] = P[pool[rng.integers(0, len(pool), len(m_cl))]]
            mask = rng.random(base.shape) < self.c["rho"]
            return np.where(mask, donor, base)
        return super().sample_prior(P)

    def retained(self, Q):
        if (self.c["no_exact_retr"]
                and self.conf is not None and len(self.conf)
                and self.c["retraction"] not in ("none", "shaped", "prod")
                and len(Q)):
            uconf = np.unique(self.conf, axis=0)
            kn = min(2, len(uconf))
            dd = NearestNeighbors(n_neighbors=kn).fit(uconf).kneighbors(Q)[0]
            d = np.where(dd[:, 0] <= 1e-6, dd[:, 1] if kn > 1 else np.inf, dd[:, 0])
            if self.c["retraction"] == "soft":
                return 1.0 - np.exp(-d ** 2 / (2 * self.eps ** 2))
            if self.c["retraction"] == "hard":
                return (d > self.eps).astype(float)
            raise ValueError(self.c["retraction"])
        return super().retained(Q)

    def fit1(self, P, A):
        if self.c["drop_thr"] == 1e-3:
            return super().fit1(P, A)
        Q = self.sample_prior(P)
        n_gen = max(len(Q), 1)
        w_q = self.retained(Q)
        # drop_thr <= 0 disables dropping completely (keeps even exact-duplicate w_q == 0 samples)
        keep = (w_q > self.c["drop_thr"]) if self.c["drop_thr"] > 0 else np.ones(len(w_q), bool)
        Q, w_q = Q[keep], w_q[keep]
        X = np.vstack([P, Q, A])
        y = np.r_[np.zeros(len(P)), np.ones(len(Q) + len(A))]
        w = np.r_[np.full(len(P), 0.5 / len(P)), 0.5 * w_q / n_gen, np.full(len(A), 0.5 / max(len(A), 1))]
        w = w / w.mean()
        if self.c["clf"] == "gbm":
            self.clf = HistGradientBoostingClassifier(
                max_iter=self.c["gbm_iter"], learning_rate=self.c["gbm_lr"], random_state=0
            ).fit(X, y, sample_weight=w)
        elif self.c["clf"] == "rf":
            self.clf = RandomForestClassifier(
                300, min_samples_leaf=5, n_jobs=int(os.environ.get("OMP_NUM_THREADS", 4)), random_state=0
            ).fit(X, y, sample_weight=w)
        elif self.c["clf"] == "mlp":
            self.clf = _mlp_fit(X, y, w)
        else:
            raise ValueError(self.c["clf"])
        return self


def run(ds, **cfg):
    c = dict(DEFAULTS); c.update(cfg)
    assert not (c["uncertainty"] and c["perflow_alert"]), "uncertainty and perflow_alert are mutually exclusive"
    df, X, src, dst, tr, ho, s_idx, anc = load(ds); fam = df["fam"].values
    naive = naive_ramp_mask(ds, df, c["naive_ramp"]); n_naive = 0
    pr_ben, _ = prob_ramp_mask(ds, df, c["prob_ramp"])
    n_prob_q, n_prob_det, n_prob_ben = 0, 0, 0
    if c["features"] == "flow":
        X = X[:, :-N_CTX]
    rng = np.random.default_rng(seed()); t_fit, t_score, n_scored = [], 0.0, 0
    P = X[rng.choice(tr, min(c["n_pos_max"], len(tr)), replace=False)]
    ka = np.where(anc & (fam != "BENIGN"))[0]
    if c["benign_only"]:
        A = np.zeros((0, X.shape[1]), X.dtype)
    else:
        A = X[rng.choice(ka, min(c["n_known_max"], len(ka)), replace=False)] if len(ka) else np.zeros((0, X.shape[1]), X.dtype)
    m = ERNPRev(c, rng)
    nrng = np.random.default_rng(10_000 + seed())
    crng = np.random.default_rng(20_000 + seed())
    wrng = np.random.default_rng(30_000 + seed())
    erng = np.random.default_rng(40_000 + seed())
    nP0, nA0 = len(P), len(A)

    def fitset(Z, n0, cap, kept):
        if not kept or len(Z) <= cap:
            return Z[-cap:]
        on = Z[n0:]
        return np.vstack([Z[:n0], on[np.sort(wrng.choice(len(on), cap - n0, replace=False))]])

    fit_args = lambda: (
        fitset(P, nP0, 2 * c["n_pos_max"], "P" in c["keep"]),
        fitset(A, nA0, 4 * c["n_known_max"], "A" in c["keep"]),
    )
    F_ref = np.load(ROOT + f"exp/results/{ds}__{c['replay']}__s{seed()}.npz")["flag"].astype(bool) if c["replay"] else None
    calc_eps = lambda Zp, q_rng=None: float(
        max(
            c["eps_mult"]
            * np.quantile(
                NearestNeighbors(n_neighbors=2)
                .fit(Zp)
                .kneighbors(
                    Zp[q_rng.choice(len(Zp), 5000, replace=False)]
                    if (q_rng is not None and len(Zp) > 5000)
                    else Zp[:5000]
                )[0][:, 1],
                0.9,
            ),
            1e-6,
        )
    )
    m.eps = calc_eps(P); eps_hist = [m.eps]
    t0 = time.time(); m.fit(P, A); t_fit.append(time.time() - t0)
    tau = calib_upper(m.score(X[ho])) if c["fpr"] == 0.01 else float(np.quantile(m.score(X[ho]), 1 - c["fpr"]))
    if c["rule"] == "post":
        tau = 0.0

    use_surge = c["surge_mult"] > 0 and c["period"] == 24
    day = stream_periods(df, s_idx, 6 if use_surge else c["period"])
    cal_day = stream_days(df, s_idx) if use_surge else None
    s = np.zeros(len(s_idx)); F = np.zeros(len(s_idx), bool)
    n_lab, n_flow = 0, 0; audit = []
    n_queried, n_prop, n_bad_prop, n_viol, n_over200, n_single_skip = 0, 0, 0, 0, 0, 0
    unique_any_idx, self_used_idx, retr_traj = set(), set(), []
    refit_at = stream_periods(df, s_idx, c["refit"])
    order = list(dict.fromkeys(day)); last_of_block = {}; last_of_cal = {}
    for i, d in enumerate(order):
        i0 = np.argmax(day == d)
        last_of_block[d] = i == len(order) - 1 or refit_at[np.argmax(day == order[i + 1])] != refit_at[i0]
        if use_surge:
            cd = cal_day[i0]
            last_of_cal[d] = (i == len(order) - 1) or (cal_day[np.argmax(day == order[i + 1])] != cd)
    pend = []
    rem_cal_B, rem_cal_F, untriaged = {}, {}, []

    for i_d, d in enumerate(order):
        idx = np.where(day == d)[0]
        t0 = time.time(); s[idx] = m.score(X[s_idx[idx]]); t_score += time.time() - t0; n_scored += len(idx)
        F[idx] = s[idx] > tau

        if c["evidence_source"] == "self":
            nb = s_idx[idx][~F[idx]]
            if len(nb):
                nb = nb[rng.choice(len(nb), min(c["n_self"], len(nb)), replace=False)]
                self_used_idx.update(int(x) for x in nb)
                P = np.vstack([P, X[nb]])
                m.conf = np.vstack(([m.conf] if m.conf is not None else []) + [X[nb]])
                if c["dedup_retr"] and m.conf is not None:
                    m.conf = np.unique(m.conf, axis=0)
                if c["eps_drift"]:
                    Pf, Af = fit_args(); m.eps = calc_eps(Pf); eps_hist.append(m.eps)
                    t0 = time.time(); m.fit(Pf, Af); t_fit.append(time.time() - t0)
                else:
                    t0 = time.time(); m.fit(*fit_args()); t_fit.append(time.time() - t0)
            continue

        if c["budget"] <= 0:
            continue

        if use_surge:
            cd = cal_day[idx[0]]
            rem_cal_B.setdefault(cd, c["budget"])
            if c["strict_flow_budget"] > 0:
                rem_cal_F.setdefault(cd, c["strict_flow_budget"])
            untriaged.append(idx)
            alert_rate = float(F[idx].mean()) if len(idx) else 0.0
            is_end = last_of_cal[d]
            if not is_end and not (alert_rate > c["surge_mult"] * c["fpr"] and rem_cal_B[cd] > 0):
                continue
            triage_idx = np.concatenate(untriaged); untriaged = []
            Bk = rem_cal_B[cd] if is_end else min(max(1, c["budget"] // 4), rem_cal_B[cd])
            fcap = (rem_cal_F[cd] if is_end else min(max(1, c["strict_flow_budget"] // 4), rem_cal_F[cd])) if c["strict_flow_budget"] > 0 else 0
        else:
            triage_idx = idx
            Bk = period_budget(d, c["period"], c["budget"])
            fcap = period_budget(d, c["period"], c["strict_flow_budget"]) if c["strict_flow_budget"] > 0 else 0

        addP, addA, idxP, idxA = [], [], [], []
        per_decisions = 0

        if c["uncertainty"] or c["perflow_alert"]:
            if c["uncertainty"]:
                pool_g = s_idx[triage_idx]
                scores_pool = np.abs(s[triage_idx] - tau)       # ascending |s - tau| (margin uncertainty)
            else:
                al_mask = F_ref[triage_idx] if F_ref is not None else (s[triage_idx] > tau)
                pool_g = s_idx[triage_idx][al_mask]
                scores_pool = -s[triage_idx][al_mask]          # descending s(x) among alerts (no k-means)
            Bk_u = min(Bk, fcap) if c["strict_flow_budget"] > 0 else Bk
            ku = min(Bk_u, len(pool_g)) if Bk_u > 0 else 0
            if ku <= 0:
                if not c["delay"]:
                    if c["analytic"] and last_of_block[d]:
                        t0 = time.time(); m.fit(*fit_args()); t_fit.append(time.time() - t0)
                    continue
                q_list = []
            else:
                ord_u = np.argsort(scores_pool, kind="stable")[:ku]
                q_list = [(int(pool_g[u]), np.array([int(pool_g[u])], dtype=np.int64)) for u in ord_u]
            for rep, sel_mem in q_list:
                n_lab += 1; n_queried += 1; per_decisions += 1
                if fam[rep] == "INJ_ramp" and c["prob_ramp"]:
                    n_prob_q += 1; pb = bool(pr_ben[rep]); n_prob_ben += int(pb); n_prob_det += int(not pb)
                is_ben = (fam[rep] == "BENIGN") or bool(naive[rep]) or bool(pr_ben[rep])
                n_naive += int(bool(naive[rep]))
                if c["label_noise"] > 0 and nrng.random() < c["label_noise"]:
                    is_ben = not is_ben
                if is_ben:
                    addP.append(X[sel_mem]); idxP.append(sel_mem); n_flow += len(sel_mem)
                elif not c["benign_only"]:
                    addA.append(X[sel_mem]); idxA.append(sel_mem); n_flow += len(sel_mem)
        else:
            al = s_idx[triage_idx][F_ref[triage_idx] if F_ref is not None else s[triage_idx] > tau]
            if len(al) == 1 and c["min_alerts"] > 1:
                n_single_skip += 1
            Bk_eff = min(Bk, fcap) if c["strict_flow_budget"] > 0 else Bk
            if len(al) < c["min_alerts"] or Bk_eff <= 0:
                if c["analytic"] and last_of_block[d]:
                    t0 = time.time(); m.fit(*fit_args()); t_fit.append(time.time() - t0)
                if not c["delay"]:
                    continue
                k = 0
            elif len(al) == 1:
                k = 1; km = None
            else:
                k = min(Bk_eff, len(al))
                km = MiniBatchKMeans(k, random_state=seed(), n_init=3).fit(X[al])

            raw_clusters = []
            for cl in range(k):
                mem = al if km is None else al[km.labels_ == cl]
                if not len(mem):
                    continue
                rep = mem[0] if km is None else mem[np.argmin(np.linalg.norm(X[mem] - km.cluster_centers_[cl], axis=1))]
                raw_clusters.append((cl, mem, int(rep)))

            if c["strict_flow_budget"] > 0 and c["strict_flow_mode"] == "seq":
                # Group propagation under a hard per-period total-flow cap (RQ1/RQ3):
                # triage largest recurring alert groups first, propagating labels until cumulative flows reach fcap.
                seq_clusters = sorted(raw_clusters, key=lambda x: (-len(x[1]), x[0]))
                rem_flows = fcap
                for cl, mem, rep in seq_clusters:
                    if rem_flows <= 0 or per_decisions >= Bk:
                        break
                    n_lab += 1; n_queried += 1; per_decisions += 1; rem_flows -= 1
                    if c["evidence"] == "rep":
                        sel_mem = np.array([rep], dtype=mem.dtype)
                    elif c["evidence"] == "oracle_pure":
                        sel_mem = mem[(fam[mem] == "BENIGN") == (fam[rep] == "BENIGN")]
                    elif c["evidence"] == "cluster":
                        sel_mem = mem
                    else:
                        raise ValueError(c["evidence"])
                    if fam[rep] == "INJ_ramp" and c["prob_ramp"]:
                        n_prob_q += 1; pb = bool(pr_ben[rep]); n_prob_ben += int(pb); n_prob_det += int(not pb)
                    is_ben = (fam[rep] == "BENIGN") or bool(naive[rep]) or bool(pr_ben[rep])
                    n_naive += int(bool(naive[rep]))
                    if c["label_noise"] > 0 and nrng.random() < c["label_noise"]:
                        is_ben = not is_ben
                    if c["att_cap"] and not is_ben and len(sel_mem) > c["att_cap"]:
                        others = sel_mem[sel_mem != rep]
                        sel_mem = np.r_[rep, wrng.choice(others, c["att_cap"] - 1, replace=False)]
                    others = sel_mem[sel_mem != rep]
                    if len(others) > rem_flows:
                        others = crng.choice(others, rem_flows, replace=False) if rem_flows > 0 else np.zeros(0, dtype=mem.dtype)
                    sel_mem = np.r_[rep, others]
                    rem_flows -= len(others)
                    used_this_group = is_ben or (not c["benign_only"])
                    if used_this_group:
                        non_rep = sel_mem[sel_mem != rep]
                        n_prop += int(len(non_rep))
                        if len(non_rep):
                            n_bad_prop += int(((fam[non_rep] == "BENIGN") != is_ben).sum())
                        grp = X[sel_mem]
                        (addP if is_ben else addA).append(grp)
                        (idxP if is_ben else idxA).append(sel_mem)
                        n_flow += len(grp)
                    if c["evidence"] == "cluster":
                        bad = fam[mem] != "BENIGN" if is_ben else fam[mem] == "BENIGN"
                        rad = float(np.linalg.norm(X[mem] - X[rep], axis=1).max())
                        audit.append((d, int(is_ben), len(mem), int(bad.sum()), fam[rep], rad))
            else:
                per = max(1, c["flow_cap"] // k) if c["flow_cap"] > 0 and k else 0
                rem_prop = (fcap - len(raw_clusters)) if c["strict_flow_budget"] > 0 else None
                rem_multi = sum(len(mem) > 1 for _, mem, _ in raw_clusters)
                for cl, mem, rep in raw_clusters:
                    n_lab += 1; n_queried += 1; per_decisions += 1
                    if c["evidence"] == "cluster":
                        sel_mem = mem
                    elif c["evidence"] == "rep":
                        sel_mem = np.array([rep], dtype=mem.dtype)
                    elif c["evidence"] == "oracle_pure":
                        sel_mem = mem[(fam[mem] == "BENIGN") == (fam[rep] == "BENIGN")]
                    else:
                        raise ValueError(c["evidence"])
                    if per and len(sel_mem) > per:
                        others = sel_mem[sel_mem != rep]
                        sel_mem = np.r_[rep, crng.choice(others, per - 1, replace=False)]
                    if fam[rep] == "INJ_ramp" and c["prob_ramp"]:
                        n_prob_q += 1; pb = bool(pr_ben[rep]); n_prob_ben += int(pb); n_prob_det += int(not pb)
                    is_ben = (fam[rep] == "BENIGN") or bool(naive[rep]) or bool(pr_ben[rep])
                    n_naive += int(bool(naive[rep]))
                    if c["label_noise"] > 0 and nrng.random() < c["label_noise"]:
                        is_ben = not is_ben
                    if c["att_cap"] and not is_ben and len(sel_mem) > c["att_cap"]:
                        others = sel_mem[sel_mem != rep]
                        sel_mem = np.r_[rep, wrng.choice(others, c["att_cap"] - 1, replace=False)]
                    if rem_prop is not None and len(mem) > 1:
                        others = sel_mem[sel_mem != rep]
                        allow = min(len(others), math.ceil(rem_prop / max(1, rem_multi))) if rem_prop > 0 else 0
                        if len(others) > allow:
                            others = crng.choice(others, allow, replace=False) if allow > 0 else np.zeros(0, dtype=mem.dtype)
                        sel_mem = np.r_[rep, others]
                        rem_prop -= len(others); rem_multi -= 1
                    used_this_group = is_ben or (not c["benign_only"])
                    if used_this_group:
                        non_rep = sel_mem[sel_mem != rep]
                        n_prop += int(len(non_rep))
                        if len(non_rep):
                            n_bad_prop += int(((fam[non_rep] == "BENIGN") != is_ben).sum())
                        grp = X[sel_mem]
                        (addP if is_ben else addA).append(grp)
                        (idxP if is_ben else idxA).append(sel_mem)
                        n_flow += len(grp)
                    if c["evidence"] == "cluster":
                        bad = fam[mem] != "BENIGN" if is_ben else fam[mem] == "BENIGN"
                        rad = float(np.linalg.norm(X[mem] - X[rep], axis=1).max())
                        audit.append((d, int(is_ben), len(mem), int(bad.sum()), fam[rep], rad))

        if use_surge:
            cd = cal_day[idx[0]]
            rem_cal_B[cd] = max(0, rem_cal_B[cd] - per_decisions)
            if c["strict_flow_budget"] > 0:
                used_now = sum(len(x) for x in idxP) + sum(len(x) for x in idxA)
                rem_cal_F[cd] = max(0, rem_cal_F[cd] - used_now)

        if c["delay"]:
            pend.append((i_d + c["delay"], addP, addA, idxP, idxA))
            rel = [q for q in pend if q[0] <= i_d]; pend = [q for q in pend if q[0] > i_d]
            addP = [g for q in rel for g in q[1]]; addA = [g for q in rel for g in q[2]]
            idxP = [g for q in rel for g in q[3]]; idxA = [g for q in rel for g in q[4]]
            if not addP and not addA:
                continue

        per_unique = set()
        for arr in idxP + idxA:
            per_unique.update(int(x) for x in arr)
        unique_any_idx.update(per_unique)
        if len(per_unique) > 200:
            n_over200 += 1
        if c["strict_flow_budget"] > 0:
            lim_f = c["strict_flow_budget"] if use_surge else fcap
            if len(per_unique) > lim_f or per_decisions > Bk:
                n_viol += 1
            assert n_viol == 0, f"strict_flow_budget violated on {ds} period {d}: {len(per_unique)} > {lim_f}"
        elif per_decisions > Bk:
            n_viol += 1

        if addP:
            m.observe(np.vstack(addP), P[-2 * c["n_pos_max"]:])
            P = np.vstack([P] + addP)
            m.conf = np.vstack(([m.conf] if m.conf is not None else []) + addP)
            if c["dedup_retr"] and m.conf is not None:
                m.conf = np.unique(m.conf, axis=0)
        if addA:
            A = np.vstack([A] + addA)
        if m.conf is not None and len(m.conf):
            retr_traj.append((str(d), int(len(m.conf)), round(m.conf.nbytes / 2 ** 20, 4)))
        if not addP and not addA:
            continue
        if c["analytic"] and not last_of_block[d]:
            continue
        Pf, Af = fit_args()
        if c["eps_drift"]:
            m.eps = calc_eps(Pf, erng); eps_hist.append(m.eps)
        t0 = time.time(); m.fit(Pf, Af); t_fit.append(time.time() - t0)
        if c["protocol"] == "ssf":
            s[triage_idx] = m.score(X[s_idx[triage_idx]])
            F[triage_idx] = s[triage_idx] > tau

    retr_mem = dict(final_rows=0, final_unique_rows=0, final_array_mb=0.0, final_knn_index_mb=0.0, trajectory=retr_traj)
    if m.conf is not None and len(m.conf):
        nn_idx = NearestNeighbors(n_neighbors=1).fit(m.conf)
        retr_mem.update(
            final_rows=int(len(m.conf)),
            final_unique_rows=int(len(np.unique(m.conf, axis=0))),
            final_array_mb=round(m.conf.nbytes / 2 ** 20, 4),
            final_knn_index_mb=round(len(pickle.dumps(nn_idx)) / 2 ** 20, 4),
        )
    label_audit = make_label_audit(
        analyst_decisions=n_lab,
        queried_flows=n_queried,
        propagated_flows=n_prop,
        flows_used_in_fit=n_flow,
        unique_flows_used_any_update=len(unique_any_idx),
        label_budget_violations=n_viol,
        incorrect_propagated_labels=n_bad_prop,
        recalibrated_tau_flows=0,
        strict_flow_budget=int(c["strict_flow_budget"]),
        strict_flow_mode=str(c["strict_flow_mode"]),
        periods_exceeding_200_flows=int(n_over200),
        self_absorbed_unlabeled_flows=int(len(self_used_idx)),
    )
    info = dict(
        cfg={k: v for k, v in c.items()},
        tau=tau,
        eps=m.eps,
        eps_history=eps_hist,
        labels_used=n_lab,
        audit=audit,
        flows_in_evidence=n_flow,
        single_alert_periods_skipped=int(n_single_skip),
        label_audit=label_audit,
        retraction_mem=retr_mem,
        naive_ramp_answers=n_naive,
        naive_ramp_flows=int(naive.sum()),
        prob_ramp_mode=c["prob_ramp"] or "none",
        prob_ramp_queries=int(n_prob_q),
        prob_ramp_detected=int(n_prob_det),
        prob_ramp_accepted_benign=int(n_prob_ben),
        actual_ramp_detect_rate=(float(n_prob_det / n_prob_q) if n_prob_q else None),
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
    t0_wall = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("ds"); ap.add_argument("--name", default="ernp_rev")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k, type=type(v), default=v)
    a = vars(ap.parse_args()); ds, name = a.pop("ds"), a.pop("name")
    s, F, info = run(ds, **a)
    info["seconds"] = round(time.time() - t0_wall)
    save(ds, name, s, F, info)
