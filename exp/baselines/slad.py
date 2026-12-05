"""SLAD (Scale Learning-based Deep Anomaly Detection, Xu et al., ICML 2023) baseline for tabular NIDS streams (R1-M5).

Self-contained PyTorch implementation of SLAD ("Fascinating Supervisory Signals and Where to Find Them: Deep Anomaly
Detection with Scale Learning", ICML 2023):
  * Generates `n_sub` random feature subspaces of varying scale ratios s_j = d_j / d and projects each subspace to a
    unified representation z_j(x) in R^{proj_dim}.
  * Constructs the self-supervised scale signal y_j(x) proportional to the subspace scale factor normalised by anchor
    benign subspace magnitude, and trains a distribution-alignment network (mu(z_j), sigma(z_j)) via Gaussian NLL.
  * Anomaly score s(x) = mean_j NLL(y_j(x); mu(z_j(x)), sigma(z_j(x))).
  * Threshold tau calibrated at 1% FPR on held-out anchor benign flows (`ho`), never recalibrated on stream benign.

Supported variants:
  * `slad` (and grid variants `slad_c10`, `slad_c40`, `slad_h64`, `slad_h256`): static self-supervised SLAD (0 online labels).
  * `slad_ben_grp`: daily causal SLAD updated ONLY on analyst-confirmed benign alert groups (B = 200/day, or _B25, _R*, _PLin/_PLog).
  * `slad_ben_flow`: daily causal SLAD updated ONLY on analyst-confirmed benign boundary flows (<= B flows/day, 0 propagation).

Usage: EXP_SEED=s python baselines/slad.py DS METHOD
"""
import sys, os, re, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (load, calib_upper, save, seed, stream_periods, period_budget,
                    naive_ramp_mask, prob_ramp_mask, make_label_audit)
from sklearn.cluster import MiniBatchKMeans

N_POS_MAX = 40000


def parse_method(method):
    prob_mode = ""
    m_work = method
    if m_work.endswith("_PLin"): prob_mode = "linear"; m_work = m_work[:-5]
    elif m_work.endswith("_PLog"): prob_mode = "logistic"; m_work = m_work[:-5]
    mm = re.fullmatch(
        r"slad(?:_(c10|c40|h64|h256))?(?:_(ben_grp|ben_flow))?"
        r"(?:_P(\d+))?(?:_B(\d+))?(?:_N(\d+))?(?:_D(\d+))?(?:_R(\d+))?",
        m_work,
    )
    if not mm:
        raise ValueError(f"Unrecognised SLAD method: {method}")
    arch, chan, p_h, b_n, n_pct, d_n, r_pct = mm.groups()
    chan = chan or "static"
    return dict(
        channel=chan,
        n_sub=10 if arch == "c10" else (40 if arch == "c40" else 20),
        hidden=64 if arch == "h64" else (256 if arch == "h256" else 128),
        proj_dim=128,
        epochs=20,
        ft_epochs=4,
        lr=1e-3,
        period=int(p_h) if p_h else 24,
        budget=0 if chan == "static" else (int(b_n) if b_n else 200),
        noise=(int(n_pct) / 100.0) if n_pct else 0.0,
        delay=int(d_n) if d_n else 0,
        naive_ramp=(int(r_pct) / 100.0) if r_pct else 0.0,
        prob_ramp=prob_mode,
    )


class SLADNet(nn.Module):
    def __init__(self, proj_dim=128, hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(proj_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
        )
        self.mu = nn.Linear(hidden, 1)
        self.raw_sigma = nn.Linear(hidden, 1)

    def forward(self, z):
        h = self.backbone(z)
        mu = self.mu(h).squeeze(-1)
        sigma = F.softplus(self.raw_sigma(h).squeeze(-1)) + 1e-3
        return mu, sigma


class SLADDetector:
    def __init__(self, in_dim, cfg, rseed, dev):
        self.c = cfg
        self.dev = dev
        self.rseed = rseed
        rng = np.random.default_rng(70_000 + rseed)
        c_sub = cfg["n_sub"]; pdim = cfg["proj_dim"]
        d_min = max(2, in_dim // 5)
        dims = np.linspace(d_min, in_dim, c_sub).round().astype(int)
        W_list, M_list, scales = [], [], []
        for dj in dims:
            idx = rng.choice(in_dim, int(dj), replace=False)
            mask = np.zeros(in_dim, dtype=np.float32); mask[idx] = 1.0
            P = np.zeros((in_dim, pdim), dtype=np.float32)
            P[idx] = rng.standard_normal((int(dj), pdim)).astype(np.float32) / np.sqrt(float(dj))
            W_list.append(P); M_list.append(mask); scales.append(float(dj) / float(in_dim))
        self.W = torch.tensor(np.stack(W_list, axis=0), device=dev)          # (C, d, pdim)
        self.M = torch.tensor(np.stack(M_list, axis=0), device=dev)          # (C, d)
        self.scales = torch.tensor(scales, dtype=torch.float32, device=dev)  # (C,)
        self.ref_norm = None
        torch.manual_seed(rseed)
        self.net = SLADNet(pdim, cfg["hidden"]).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], weight_decay=1e-5)

    def _views_and_targets(self, xb):
        # xb: (B, d) -> z: (B, C, pdim), y: (B, C)
        z = torch.einsum("bd,cdp->bcp", xb, self.W)
        sub_norm = torch.sqrt((xb[:, None, :] ** 2 * self.M[None, :, :]).sum(-1) + 1e-6)
        y = self.scales[None, :] * (sub_norm / self.ref_norm[None, :])
        return z, y

    def fit_initial(self, P):
        torch.set_grad_enabled(True)
        Xp = torch.tensor(P, dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            sub_n = []
            for i in range(0, len(Xp), 4096):
                b = Xp[i:i + 4096]
                sub_n.append(torch.sqrt((b[:, None, :] ** 2 * self.M[None, :, :]).sum(-1) + 1e-6))
            self.ref_norm = torch.cat(sub_n, dim=0).mean(0).clamp_min(1e-4)
        self._train_epochs(Xp, self.c["epochs"])

    def fine_tune(self, P):
        torch.set_grad_enabled(True)
        Xp = torch.tensor(P, dtype=torch.float32, device=self.dev)
        self._train_epochs(Xp, self.c["ft_epochs"], lr=self.c["lr"] * 0.5)

    def _train_epochs(self, Xp, epochs, lr=None):
        if lr is not None:
            for pg in self.opt.param_groups:
                pg["lr"] = lr
        self.net.train()
        g = torch.Generator(device="cpu").manual_seed(self.rseed)
        bs = 256
        for _ in range(epochs):
            perm = torch.randperm(len(Xp), generator=g)
            for bi in range(0, len(Xp), bs):
                xb = Xp[perm[bi:bi + bs].to(self.dev)]
                z, y = self._views_and_targets(xb)
                mu, sigma = self.net(z)
                loss = (0.5 * ((y - mu) / sigma) ** 2 + torch.log(sigma)).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.net.eval()

    def score(self, Z):
        self.net.eval()
        bs = 4096 if self.dev.type == "cuda" else 1024
        out = []
        with torch.no_grad():
            for i in range(0, len(Z), bs):
                xb = torch.tensor(Z[i:i + bs], dtype=torch.float32, device=self.dev)
                z, y = self._views_and_targets(xb)
                mu, sigma = self.net(z)
                nll = (0.5 * ((y - mu) / sigma) ** 2 + torch.log(sigma)).mean(dim=1)
                out.append(nll.cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0, np.float64)


def run(ds, method):
    c = parse_method(method)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

    mdl = SLADDetector(X.shape[1], c, seed(), dev)
    t_fit, t_score, n_scored = [], 0.0, 0
    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.time(); mdl.fit_initial(P)
    if dev.type == "cuda": torch.cuda.synchronize()
    t_fit.append(time.time() - t0)
    tau = calib_upper(mdl.score(X[ho]))

    day = stream_periods(df, s_idx, c["period"])
    order = list(dict.fromkeys(day))
    s = np.zeros(len(s_idx)); F_out = np.zeros(len(s_idx), bool)
    n_lab, n_queried, n_prop, n_flow, n_bad_prop, n_viol = 0, 0, 0, 0, 0, 0
    n_naive, n_prob_q, n_prob_det, n_prob_ben = 0, 0, 0, 0
    unique_any = set()
    pend = []

    if c["budget"] <= 0:
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.time(); s = mdl.score(X[s_idx])
        if dev.type == "cuda": torch.cuda.synchronize()
        t_score = time.time() - t0; n_scored = len(s_idx)
        F_out = s > tau
    else:
        for i_d, d in enumerate(order):
            idx = np.where(day == d)[0]
            if dev.type == "cuda": torch.cuda.synchronize()
            t0 = time.time(); s[idx] = mdl.score(X[s_idx[idx]])
            if dev.type == "cuda": torch.cuda.synchronize()
            t_score += time.time() - t0; n_scored += len(idx)
            F_out[idx] = s[idx] > tau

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
                al = s_idx[idx][F_out[idx]]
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
                if dev.type == "cuda": torch.cuda.synchronize()
                t0 = time.time(); mdl.fine_tune(fit_window())
                if dev.type == "cuda": torch.cuda.synchronize()
                t_fit.append(time.time() - t0)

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
        tau=float(tau),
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
    return s, F_out, info


if __name__ == "__main__":
    t0 = time.time()
    ds_arg, m_arg = sys.argv[1], sys.argv[2]
    sc, fl, inf = run(ds_arg, m_arg)
    inf["seconds"] = round(time.time() - t0)
    save(ds_arg, m_arg, sc, fl, inf)
