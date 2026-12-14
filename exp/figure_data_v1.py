"""Time-resolved v1 data for Figures 4 and 9, computed strictly from verified K5A/v1 .npz outputs (no model is run).
Outputs:
  exp/reports/access_rev/fig_rq2_timeline_v1.csv
  exp/reports/access_rev/fig_ton_timeline_v1.csv
"""
import os
import sys
import importlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import seeded_name

REV = os.path.join(HERE, "reports", "access_rev")
os.makedirs(REV, exist_ok=True)


def runs(base, methods, seeds=range(5)):
    for s in seeds:
        os.environ["EXP_SEED"] = str(s)
        import common
        importlib.reload(common)
        ds = seeded_name(base, s)
        df, X, src, dst, tr, ho, s_idx, anc = common.load(ds)
        del X
        for m in methods:
            p = common.RESULTS + f"{ds}__{m}__s{s}.npz"
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            yield s, m, df, s_idx, np.load(p)["flag"].astype(bool)


def main():
    rq2_methods = [
        "ernp_K5A",
        "abl_evid_rep_K5A",
        "ernp_B25_K5A",
        "ernp_B0_K5A",
        "abl_self_K5A",
        "ernp_K5A_R100",
        "ssf_causal",
    ]
    rows = []
    for s, m, df, s_idx, fl in runs("CIDDS_ctx_injvalidinit_bf", rq2_methods):
        t = df["t"].values[s_idx]
        day = ((t - df["t"].min()) // 86400).astype(int)
        fam = df["fam"].values[s_idx]
        inj = np.isin(fam, ["INJ_ramp", "INJ_attack"])
        ben = fam == "BENIGN"
        for d in np.unique(day):
            k = day == d
            rows.append(
                dict(
                    dataset="CIDDS_ctx_injvalidinit_bf",
                    method=m,
                    seed=s,
                    day=int(d),
                    inj_alert=float(fl[k & inj].mean()) if (k & inj).any() else np.nan,
                    n_ramp=int((k & (fam == "INJ_ramp")).sum()),
                    n_payload=int((k & (fam == "INJ_attack")).sum()),
                    FPR=float(fl[k & ben].mean()),
                )
            )
    pd.DataFrame(rows).to_csv(os.path.join(REV, "fig_rq2_timeline_v1.csv"), index=False)
    print("wrote exp/reports/access_rev/fig_rq2_timeline_v1.csv")

    ton_methods = ["ernp_K5A", "ernp_P4_K5A", "ssf_causal", "ssf_causal_P4", "owad_lr3"]
    rows_t = []
    for s, m, df, s_idx, fl in runs("ToN_ctx", ton_methods):
        t = df["t"].values[s_idx]
        b = (t // (4 * 3600)).astype(np.int64)
        ben = df["fam"].values[s_idx] == "BENIGN"
        burst = (df["src"].values[s_idx] == "192.168.1.1") & (
            pd.to_datetime(t, unit="s").strftime("%Y-%m-%d %H") == "2019-04-29 12"
        )
        for v in np.unique(b):
            k = (b == v) & ben
            if k.any():
                rows_t.append(
                    dict(
                        method=m,
                        seed=s,
                        bin_start=int(v) * 4 * 3600,
                        n_benign=int(k.sum()),
                        n_burst=int((k & burst).sum()),
                        FPR=float(fl[k].mean()),
                    )
                )
    pd.DataFrame(rows_t).to_csv(os.path.join(REV, "fig_ton_timeline_v1.csv"), index=False)
    print("wrote exp/reports/access_rev/fig_ton_timeline_v1.csv")


if __name__ == "__main__":
    main()
