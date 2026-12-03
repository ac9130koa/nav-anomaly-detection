"""
E6 (final paper): are the models learning NAV anomalies or the error generator's signature?
Also: ETF market prices versus mutual fund NAVs.

  a. Placebo injection: the same error placements (same funds, days, and types as the
     seed-42 draw) are labeled, but the NAV is left unchanged. If models still "detect"
     these labels, they are learning where the generator puts errors, not what errors do.
  b. Generic-abnormality model: logistic regression on the 60-day z-score alone, which
     carries no type-specific signature, against the three-feature baseline.
  c. Agreement with a label-free detector: overlap between the baseline's and the
     isolation forest's top-5% fund-days on clean days.
  d. Real-data check without injected labels: on true NAVs, among clean fund-days with a
     large idiosyncratic move (|beta-adjusted z| >= 4), does each method rank moves that
     reverse the next day (bad-print signature) above moves that persist? AUC per method.
     Next-day information is used only to define the check, never as a feature.
  e. Vehicle check: the full comparison repeated on mutual funds only (published NAVs)
     and on ETFs only (closing market prices, the NAV proxy).
Outputs: results/m2/e6_*.csv
"""
from m2_common import *  # noqa: F401,F403
from sklearn.metrics import roc_auc_score

R = m.RESULTS
LR3 = "Logistic, M1 features"
REPS = 5


def placebo_dataset():
    raw = m.download()
    close, dist, universe = m.clean_prices(raw)
    universe = m.assign_holdout(universe)
    panel = m.build_panel(close, dist, universe)
    p, ev = m.inject_errors(panel, seed=m.SEED)
    p["obs"] = p["close"]                    # undo every error; keep labels, echo days, types
    d = m.add_features(p)
    d["period"] = m.period(d["date"])
    return d, universe


def main():
    log = log_to(R / "e6_log.txt")
    d = m.build_dataset()["data"]
    uni = pd.read_csv(R / "e0_universe.csv").set_index("ticker")
    dev = development_set(d)

    # ---------------------------------------------------------------- a. placebo
    dp, _ = placebo_dataset()
    devp = development_set(dp)
    rows = []
    for rep in range(2):
        fold = mm.group_folds(devp, 5, rep)
        for f in range(5):
            tr, te = devp[fold != f], devp[fold == f].reset_index(drop=True)
            sup = mm.make_supervised(rep)
            sc = {"Random review (no information)": np.zeros(len(te)),
                  "Rule: benchmark-adjusted move": mm.rule_scores(te)["Rule: benchmark-adjusted move"]}
            for name in [LR3, "Logistic, full features", "Gradient boosting", "Random forest"]:
                est, feats = sup[name]
                sc[name] = mm.fit_score(est, feats, tr, te)
            et = event_table(te)
            for name, s in sc.items():
                h = m.event_hits(te, m.review_top(s, m.MAIN_BUDGET, rep))
                for k, v in h.groupby(et["atype"].reindex(h.index).values).mean().items():
                    rows.append(dict(method=name, rep=rep, fold=f, atype=k, recall=v, n=int((et.atype == k).sum())))
                rows.append(dict(method=name, rep=rep, fold=f, atype="all", recall=h.mean(), n=len(h)))
        log(f"a: placebo repeat {rep} done")
    pd.DataFrame(rows).to_csv(R / "e6_placebo.csv", index=False)

    # ---------------------------------------------------------------- b, c, d on the real panel
    rows_b, rows_c, rows_d = [], [], []
    big = None
    for rep in range(REPS):
        fold = mm.group_folds(dev, 5, rep)
        foldp = mm.group_folds(devp, 5, rep)
        for f in range(5):
            tr, te = dev[fold != f], dev[fold == f].reset_index(drop=True)
            est, feats = mm.make_supervised(rep)[LR3]
            s3 = mm.fit_score(est, feats, tr, te)
            s1 = mm.fit_score(mm.lr_full(), ["abs_z60"], tr, te)
            et = event_table(te)
            for name, s in [("Logistic, z-score only", s1), (LR3, s3)]:
                h = m.event_hits(te, m.review_top(s, m.MAIN_BUDGET, rep))
                r = h.groupby(et["atype"].reindex(h.index).values).mean().to_dict()
                rows_b.append(dict(method=name, rep=rep, fold=f, all=h.mean(), **r))
            if rep == 0:
                s_if = mm.iforest_scores(tr, te, rep)
                a = m.review_top(s3, 0.05, 0)
                b = m.review_top(s_if, 0.05, 0)
                c = te["is_anomaly"].to_numpy() == 0
                inter, union = (a & b & c).sum(), ((a | b) & c).sum()
                rows_c.append(dict(fold=f, jaccard_clean=inter / union, share_of_lr_clean_flags_also_if=inter / (a & c).sum(),
                                   expected_if_independent=0.05))
                # d. models trained on injected data, scored on TRUE NAVs of the same test funds
                trp_groups = set(tr.group)
                tep = devp[~devp.group.isin(trp_groups)].reset_index(drop=True)
                s3p = est.predict_proba(tep[feats].to_numpy())[:, 1]
                iso = __import__("sklearn.ensemble", fromlist=["IsolationForest"]).IsolationForest(
                    n_estimators=200, random_state=0, n_jobs=-1).fit(tr[m.FULL_FEATURES].to_numpy())
                sifp = -iso.score_samples(tep[m.FULL_FEATURES].to_numpy())
                gb, gf = mm.make_supervised(0)["Gradient boosting"]
                gb.fit(tr[gf].to_numpy(), tr["is_anomaly"].to_numpy())
                sgb = gb.predict_proba(tep[gf].to_numpy())[:, 1]
                tep = tep.assign(s_lr=s3p, s_if=sifp, s_gb=sgb, s_rule=tep["abs_adj_ret"].to_numpy(),
                                 s_z=tep["abs_z60"].to_numpy(), s_peer=tep["abs_vs_class_med"].to_numpy())
                big = pd.concat([big, tep.assign(fold=f)]) if big is not None else tep.assign(fold=f)
        log(f"b/c: repeat {rep} done")
    pd.DataFrame(rows_b).to_csv(R / "e6_generic_model.csv", index=False)
    pd.DataFrame(rows_c).to_csv(R / "e6_agreement.csv", index=False)

    # reversal check on true NAVs
    s = big.sort_values(["ticker", "date"]).copy()
    s["next_resid"] = s.groupby("ticker")["resid"].shift(-1)
    s = s[(s.abs_zbeta >= 4) & s.next_resid.notna()]
    s["reverses"] = ((np.sign(s.next_resid) == -np.sign(s.resid)) & (s.next_resid.abs() >= 0.5 * s.resid.abs())).astype(int)
    for col, name in [("s_rule", "Rule: benchmark-adjusted move"), ("s_z", "60-day z-score alone"),
                      ("s_peer", "Gap to peer median alone"), ("s_lr", LR3), ("s_gb", "Gradient boosting"),
                      ("s_if", "Isolation forest (no labels)")]:
        rows_d.append(dict(method=name, auc_reversal=roc_auc_score(s.reverses, s[col]), n_days=len(s),
                           n_reversing=int(s.reverses.sum())))
    pd.DataFrame(rows_d).to_csv(R / "e6_reversal_auc.csv", index=False)
    s[["date", "ticker", "resid", "next_resid", "abs_zbeta", "reverses", "s_lr", "s_if"]].to_csv(R / "e6_reversal_days.csv", index=False)
    log("d: reversal check done")

    # ---------------------------------------------------------------- e. vehicle split
    veh = dev["ticker"].map(uni["vehicle"])
    rows_e = []
    for vname in ["mutual fund", "ETF"]:
        dv = dev[veh == vname].reset_index(drop=True)
        for rep in range(REPS):
            fold = mm.group_folds(dv, 5, rep)
            for f in range(5):
                tr, te = dv[fold != f], dv[fold == f].reset_index(drop=True)
                sc = {k: v for k, v in mm.rule_scores(te).items() if k != "Rule: raw move"}
                sup = mm.make_supervised(rep)
                for name in [LR3, "Gradient boosting"]:
                    est, feats = sup[name]
                    sc[name] = mm.fit_score(est, feats, tr, te)
                sc["Isolation forest (no labels)"] = mm.iforest_scores(tr, te, rep)
                for name, v in sc.items():
                    rows_e.append(dict(vehicle=vname, method=name, rep=rep, fold=f,
                                       **m.detection_metrics(te, m.review_top(v, m.MAIN_BUDGET, rep))))
        log(f"e: {vname} done")
    pd.DataFrame(rows_e).to_csv(R / "e6_vehicle.csv", index=False)
    # noise level by vehicle: SD of the beta-adjusted residual on clean days
    clean = dev[dev.is_anomaly == 0].assign(vehicle=veh[dev.is_anomaly == 0].values)
    clean.groupby(["asset_class", "vehicle"])["resid"].std().mul(1e4).rename("resid_sd_bps").to_csv(R / "e6_noise_by_vehicle.csv")
    log("done")


if __name__ == "__main__":
    main()
