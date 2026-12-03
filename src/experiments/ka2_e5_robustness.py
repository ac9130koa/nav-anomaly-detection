"""
E5 (final paper): robustness checks promised in Milestone 2.

  a. Guarded control: the expert rule's two flags reviewed first, then the logistic
     ranking. Scored on the 25 development folds, on the unseen-type folds (repeats 0-1,
     same design as E3), and on the holdout cells (same design as E4).
  b. Calibration of the baseline logistic regression (class-weighted), before and after
     Platt scaling fit inside each training fold (inner grouped 3-fold), repeat 0.
  c. Error-size mix: event recall re-weighted to small-heavy and large-heavy size mixes.
  d. Injection rate: 0.5%, 1%, and 2% of fund-days, repeat 0 (5 folds).
Outputs: results/m2/e5_*.csv
"""
from m2_common import *  # noqa: F401,F403
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest

R = m.RESULTS
LR3 = "Logistic, M1 features"


def tier(d):
    flat = (d["zero_move"] == 1) & (d["bench_abs"] >= mm.FLAT_MOVE)
    ex_gap = (d["is_ex"] == 1) & (d["ex_ratio"] > 0.5)
    return (flat | ex_gap).astype(float).to_numpy()


def lr3():
    est, feats = mm.make_supervised(0)[LR3]
    return est, feats


def guarded(test, s_lr):
    return tier(test) + m.pct_rank(s_lr)


def blend(s_lr, s_if, w=0.5):
    return w * m.pct_rank(s_lr) + (1 - w) * m.pct_rank(s_if)


def hits_of(test, score, label, **keys):
    h = m.event_hits(test, m.review_top(score, m.MAIN_BUDGET, keys.get("rep", 0)))
    return pd.DataFrame(dict(method=label, event_id=h.index, hit=h.values, **keys))


def part_a(dev, d, log):
    rows, hits = [], []
    # in-distribution: 25 folds
    for rep in range(5):
        fold = mm.group_folds(dev, 5, rep)
        for f in range(5):
            tr, te = dev[fold != f], dev[fold == f].reset_index(drop=True)
            est, feats = lr3()
            s_lr = mm.fit_score(est, feats, tr, te)
            s_if = mm.iforest_scores(tr, te, rep)
            for name, s in [("Guarded logistic (expert flags first)", guarded(te, s_lr)),
                            ("Fixed 50/50 blend (logistic + isolation forest)", blend(s_lr, s_if))]:
                for b in m.BUDGETS:
                    rows.append(dict(method=name, rep=rep, fold=f, budget=b,
                                     **m.detection_metrics(te, m.review_top(s, b, rep))))
                hits.append(hits_of(te, s, name, setting="seen", rep=rep, fold=f))
        log(f"a: in-distribution repeat {rep} done")
    pd.DataFrame(rows).to_csv(R / "e5_guarded_cv.csv", index=False)
    # unseen types: repeats 0-1, same configs as E3
    configs = {k: [k] for k in m.ERROR_TYPES}
    configs["realistic pair (stale_partial + accrual_drift)"] = list(m.REALISTIC_TYPES)
    for rep in range(2):
        fold = mm.group_folds(dev, 5, rep)
        for f in range(5):
            tr_all, te = dev[fold != f], dev[fold == f].reset_index(drop=True)
            for cfg, types in configs.items():
                tr = mm.drop_types(tr_all, types)
                est, feats = lr3()
                s_lr = mm.fit_score(est, feats, tr, te)
                s_if = mm.iforest_scores(tr, te, rep)
                for name, s in [("Guarded logistic (expert flags first)", guarded(te, s_lr)),
                                ("Fixed 50/50 blend (logistic + isolation forest)", blend(s_lr, s_if))]:
                    hits.append(hits_of(te, s, name, setting=cfg, rep=rep, fold=f))
        log(f"a: unseen-type repeat {rep} done")
    pd.concat(hits).to_csv(R / "e5_guarded_event_hits.csv", index=False)
    # holdout cells, ten draws, same training as E4
    est, feats = lr3()
    est.fit(dev[feats].to_numpy(), dev["is_anomaly"].to_numpy())
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(dev[m.FULL_FEATURES].to_numpy())
    hh = []
    cells = {"Seen funds, future period": (False, "future"), "Unseen funds, development period": (True, "past"),
             "Unseen funds, future period": (True, "future")}
    for s in range(42, 52):
        ds = d if s == m.SEED else m.build_dataset(seed=s)["data"]
        for cell, (hold, per) in cells.items():
            te = ds[(ds.holdout_fund == hold) & (ds.period == per)].reset_index(drop=True)
            s_lr = est.predict_proba(te[feats].to_numpy())[:, 1]
            s_if = -iso.score_samples(te[m.FULL_FEATURES].to_numpy())
            grp = te.groupby("event_id")["group"].first()
            for name, sc in [("Guarded logistic (expert flags first)", guarded(te, s_lr)),
                             ("Fixed 50/50 blend (logistic + isolation forest)", blend(s_lr, s_if))]:
                h = m.event_hits(te, m.review_top(sc, m.MAIN_BUDGET, s))
                hh.append(pd.DataFrame(dict(cell=cell, draw=s, method=name, event_id=h.index, hit=h.values,
                                            group=grp.reindex(h.index).values)))
    H = pd.concat(hh)
    H.to_csv(R / "e5_guarded_holdout_hits.csv", index=False)
    # fund-cluster bootstrap against the stored E4 hits for the baseline and the rule
    e4 = pd.read_csv(R / "e4_event_hits.csv")
    allh = pd.concat([H, e4[["cell", "draw", "method", "event_id", "hit", "group"]]])
    rng = np.random.default_rng(m.SEED)
    out = []
    for cell, hc in allh.groupby("cell"):
        groups = np.array(sorted(hc.group.unique()))
        cnt = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
        agg = hc.groupby(["method", "group"])["hit"].agg(["sum", "size"]).reset_index()
        rec = {}
        for meth, a in agg.groupby("method"):
            a = a.set_index("group").reindex(groups).fillna(0)
            rec[meth] = (a["sum"].sum() / a["size"].sum(), (cnt @ a["sum"].to_numpy()) / (cnt @ a["size"].to_numpy()))
        for meth in ["Guarded logistic (expert flags first)", "Fixed 50/50 blend (logistic + isolation forest)"]:
            pt, bs = rec[meth]
            dlr = bs - rec[LR3][1]
            out.append(dict(cell=cell, method=meth, recall=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                            diff_vs_lr_m1=pt - rec[LR3][0], diff_lo=np.percentile(dlr, 2.5),
                            diff_hi=np.percentile(dlr, 97.5)))
    pd.DataFrame(out).to_csv(R / "e5_guarded_holdout.csv", index=False)
    log("a: holdout done")


def ece(p, y, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    df = pd.DataFrame(dict(p=p, y=y, q=q))
    g = df.groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((g.n * (g.p - g.y).abs()).sum() / g.n.sum()), g


def part_b(dev, log):
    rows, rel = [], []
    fold = mm.group_folds(dev, 5, 0)
    for f in range(5):
        tr, te = dev[fold != f], dev[fold == f].reset_index(drop=True)
        est, feats = lr3()
        p_raw = mm.fit_score(est, feats, tr, te)
        # Platt scaling fit on inner out-of-fold scores of the training funds only
        inner = mm.group_folds(tr, 3, 100 + f)
        oof = np.zeros(len(tr))
        for k in range(3):
            e2, _ = lr3()
            oof[inner == k] = mm.fit_score(e2, feats, tr[inner != k], tr[inner == k])
        logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
        platt = LogisticRegression(C=1e6, max_iter=2000).fit(logit(oof).reshape(-1, 1), tr["is_anomaly"].to_numpy())
        p_cal = platt.predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]
        y = te["is_anomaly"].to_numpy()
        for name, p in [("Class-weighted logistic (as trained)", p_raw), ("After Platt scaling", p_cal)]:
            e, g = ece(p, y)
            rows.append(dict(version=name, fold=f, brier=float(np.mean((p - y) ** 2)), ece=e,
                             mean_pred=float(p.mean()), base_rate=float(y.mean()),
                             recall5=m.detection_metrics(te, m.review_top(p, 0.05, 0))["event_recall"]))
            rel.append(g.assign(version=name, fold=f).reset_index())
    pd.DataFrame(rows).to_csv(R / "e5_calibration.csv", index=False)
    pd.concat(rel).to_csv(R / "e5_reliability.csv", index=False)
    log("b: calibration done")


def part_c():
    hits = pd.read_csv(R / "e1_event_hits.csv")
    ev = pd.read_csv(R / "e0_events.csv")[["event_id", "size_bps"]]
    hits = hits.merge(ev, on="event_id")
    hits["bucket"] = m.size_bucket(hits["size_bps"]).astype(str)
    rb = hits.pivot_table(index="method", columns="bucket", values="hit", aggfunc="mean")
    share = hits[hits.method == LR3].groupby("bucket").size()
    share = share / share.sum()
    mixes = {"As injected": share.to_dict(),
             "Small-heavy (60/30/10)": {"<10 bps": .6, "10-50 bps": .3, ">=50 bps": .1},
             "Large-heavy (10/30/60)": {"<10 bps": .1, "10-50 bps": .3, ">=50 bps": .6}}
    rows = []
    for meth in rb.index:
        r = {"method": meth}
        for name, w in mixes.items():
            r[name] = sum(w[b] * rb.loc[meth, b] for b in w)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(R / "e5_size_mix.csv", index=False)
    pd.DataFrame(mixes).to_csv(R / "e5_size_mix_weights.csv")


def part_d(log):
    raw = m.download()
    close, dist, universe = m.clean_prices(raw)
    universe = m.assign_holdout(universe)
    panel = m.build_panel(close, dist, universe)
    rows = []
    for rate in [0.005, 0.01, 0.02]:
        p, _ = m.inject_errors(panel, seed=m.SEED, rate=rate)
        dd = m.add_features(p)
        dd["period"] = m.period(dd["date"])
        dv = development_set(dd)
        fold = mm.group_folds(dv, 5, 0)
        for f in range(5):
            tr, te = dv[fold != f], dv[fold == f].reset_index(drop=True)
            sc = mm.rule_scores(te)
            est, feats = lr3()
            s_lr = mm.fit_score(est, feats, tr, te)
            gb, gfe = mm.make_supervised(0)["Gradient boosting"]
            s = {"Rule: benchmark-adjusted move": sc["Rule: benchmark-adjusted move"],
                 "Rule: expert checks": sc["Rule: expert checks"], LR3: s_lr,
                 "Gradient boosting": mm.fit_score(gb, gfe, tr, te),
                 "Isolation forest (no labels)": mm.iforest_scores(tr, te, 0),
                 "Guarded logistic (expert flags first)": guarded(te, s_lr)}
            for name, v in s.items():
                rows.append(dict(rate=rate, fold=f, method=name,
                                 **m.detection_metrics(te, m.review_top(v, 0.05, 0))))
        log(f"d: rate {rate} done")
    pd.DataFrame(rows).to_csv(R / "e5_injection_rate.csv", index=False)


def main():
    log = log_to(R / "e5_log.txt")
    d = m.build_dataset()["data"]
    dev = development_set(d)
    part_c()
    part_b(dev, log)
    part_a(dev, d, log)
    part_d(log)
    log("done")


if __name__ == "__main__":
    main()
