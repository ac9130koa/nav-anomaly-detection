"""
Final-paper figures and tables that use E5 and E6 (run after m2_tables_figures.py):
  figures/ka2_fig3_unseen_types.png   unseen-type heatmap with the guarded control added
  figures/ka2_fig4_workload.png       event recall against analyst workload
  results/m2/tables/t_operational.csv workload, true finds, and false alarms per 100 funds per day
"""
from m2_common import *  # noqa: F401,F403
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from m2_tables_figures import SEQ, INK, INK2, GRID, SURF, SERIES, TYPE_LABEL, TYPE_ORDER, style

R, T = m.RESULTS, m.RESULTS / "tables"
LR3, ADJ, EXP, GU = ("Logistic, M1 features", "Rule: benchmark-adjusted move", "Rule: expert checks",
                     "Guarded logistic (expert flags first)")
REVIEW_MINUTES = 10          # illustrative analyst time per review


def fig3():
    loto = pd.read_csv(T / "t_unseen_types.csv", index_col=0)
    h = pd.read_csv(R / "e5_guarded_event_hits.csv").merge(pd.read_csv(R / "e0_events.csv")[["event_id", "atype"]], on="event_id")
    g = {}
    for cfg in loto.index:
        types = m.REALISTIC_TYPES if cfg.startswith("realistic") else [cfg]
        x = h[(h.setting == cfg) & h.atype.isin(types) & (h.method == GU)]
        g[cfg] = x.hit.mean()
    loto["Unseen: Guarded logistic"] = pd.Series(g)
    e1 = pd.read_csv(R / "e1_event_hits.csv").merge(pd.read_csv(R / "e0_events.csv")[["event_id", "atype"]], on="event_id")
    seen = e1[(e1.rep < 2) & (e1.method == LR3)]
    s = {k: seen[seen.atype == k].hit.mean() for k in m.ERROR_TYPES}
    s["realistic pair (stale_partial + accrual_drift)"] = seen[seen.atype.isin(m.REALISTIC_TYPES)].hit.mean()
    loto["Seen: Logistic (M1)"] = pd.Series(s)
    loto.to_csv(T / "t_unseen_types_final.csv")
    cols = ["Seen: Logistic (M1)", "Unseen: Logistic (M1, 3 features)", "Unseen: Logistic (10 features)",
            "Unseen: Decision tree", "Unseen: Random forest", "Unseen: Gradient boosting",
            "Unseen: Guarded logistic", "Unseen: Isolation forest", "Best single feature"]
    lab = ["Logistic\n(M1)", "Logistic\n(M1)", "Logistic\n(10 feat.)", "Decision\ntree", "Random\nforest",
           "Gradient\nboosting", "Guarded\nlogistic", "Isolation\nforest", "Best single\nfeature*"]
    rows = TYPE_ORDER + ["realistic pair (stale_partial + accrual_drift)"]
    rlab = [TYPE_LABEL[k] for k in TYPE_ORDER] + ["Both realistic types"]
    M = loto.reindex(rows)[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), lab, fontsize=7.5)
    ax.set_yticks(range(len(rows)), rlab)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x in [0.5, 6.5]:
        ax.axvline(x, color="white", lw=4)
    ax.text(0, -0.8, "Type in\ntraining", ha="center", fontsize=8, color=INK2)
    ax.text(3.5, -0.8, "Type removed from training (models refit)", ha="center", fontsize=8, color=INK2)
    ax.text(7.5, -0.8, "No labels used", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(len(rows) - 0.5, -1.25)
    fig.tight_layout()
    fig.savefig(m.FIGURES / "ka2_fig3_unseen_types.png", bbox_inches="tight")
    plt.close(fig)


def operational():
    e1 = pd.read_csv(R / "e1_fold_metrics.csv")
    g = pd.read_csv(R / "e5_guarded_cv.csv")
    allm = pd.concat([e1[e1.method.isin([ADJ, EXP, LR3])], g[g.method == GU]])
    s = allm.groupby(["method", "budget"])[["event_recall", "day_precision"]].mean().reset_index()
    nat = pd.read_csv(T / "t_natural_rules.csv", index_col=0)
    rows = []
    for r in s.itertuples():
        rows.append(dict(method=r.method, setting=f"{int(r.budget * 100)}% budget", review_rate=r.budget,
                         event_recall=r.event_recall, day_precision=r.day_precision))
    for k, lab in [("Rule: benchmark-adjusted move > 50 bps", ADJ),
                   ("Rule: expert checks (flat NAV, ex-date gap, or > 50 bps)", EXP)]:
        x = nat.loc[k]
        rows.append(dict(method=lab, setting="own threshold, no budget", review_rate=x.review_rate,
                         event_recall=x.event_recall, day_precision=x.day_precision))
    op = pd.DataFrame(rows)
    op["reviews_per_100_funds_day"] = 100 * op.review_rate
    op["true_error_days_per_100_funds_day"] = op.reviews_per_100_funds_day * op.day_precision
    op["false_alarms_per_100_funds_day"] = op.reviews_per_100_funds_day * (1 - op.day_precision)
    op["false_alarms_per_true_error_day"] = (1 - op.day_precision) / op.day_precision
    op["analyst_hours_per_100_funds_year"] = op.reviews_per_100_funds_day * 252 * REVIEW_MINUTES / 60
    op.to_csv(T / "t_operational.csv", index=False)
    return op


def fig4(op):
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    show = [(ADJ, "Adjusted 50 bps rule", SERIES[0]), (EXP, "Expert rule", SERIES[1]),
            (LR3, "Logistic (M1, baseline)", SERIES[2]), (GU, "Guarded logistic", SERIES[3])]
    for meth, lab, col in show:
        x = op[(op.method == meth) & op.setting.str.endswith("budget")].sort_values("review_rate")
        ax.plot(x.reviews_per_100_funds_day, x.event_recall, color=col, lw=2, marker="o", ms=4.5, mec=SURF, mew=1, label=lab)
    for meth, col, dy in [(ADJ, SERIES[0], -62), (EXP, SERIES[1], 10)]:
        x = op[(op.method == meth) & (op.setting == "own threshold, no budget")].iloc[0]
        ax.scatter([x.reviews_per_100_funds_day], [x.event_recall], s=60, marker="D", color=col, edgecolor=INK, lw=0.6, zorder=5)
        ax.annotate(f"at its own 50 bps threshold\n({x.reviews_per_100_funds_day:.0f} reviews, recall {x.event_recall:.2f})",
                    (x.reviews_per_100_funds_day, x.event_recall), xytext=(-6, dy), textcoords="offset points",
                    ha="right", fontsize=7.5, color=INK2)
    ax.set_xlabel("Reviews per 100 funds per trading day")
    ax.set_ylabel("Event recall (25 folds)")
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 0.8)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(m.FIGURES / "ka2_fig4_workload.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig3()
    op = operational()
    fig4(op)
    pd.set_option("display.width", 250)
    print(op.round(3).to_string())
