"""Model training and evaluation shared by the simulated and the real dataset."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log(x):
    """Tames long-tailed values such as spend, and accepts negatives."""
    return np.sign(x) * np.log1p(np.abs(x))


def candidates() -> dict:
    # Settings were fixed in advance, not tuned on the test period.
    return {
        "logistic_regression": make_pipeline(
            FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(alpha=10, max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=0),
    }


def split_dates(dates, horizon_days, n_test=1, n_validation=1):
    """Time split with a gap: a training label window must end before testing starts."""
    dates, gap = sorted(pd.Timestamp(d) for d in dates), pd.Timedelta(days=horizon_days)
    test = dates[-n_test:]
    train = [d for d in dates if d + gap <= test[0]]
    validation = train[-n_validation:]
    fit = [d for d in train if d + gap <= validation[0]] if validation else []
    if not fit:
        raise ValueError("Not enough history for a time split. Create more days of data.")
    return {"fit": fit, "validation": validation, "train": train, "test": test}


def stack(snapshots, dates):
    x = pd.concat([snapshots[d][0] for d in dates])
    y = pd.concat([snapshots[d][1] for d in dates])
    return x, y


def score_metrics(y, score, is_probability=True) -> dict:
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    top = np.argsort(-score, kind="stable")[:max(1, round(len(y) * 0.10))]
    result = {
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
        "precision_top_10pct": y[top].mean(),
        "lift_top_10pct": y[top].mean() / y.mean(),
        "churners_found_top_10pct": y[top].sum() / y.sum(),
    }
    if is_probability:
        result["brier"] = brier_score_loss(y, score)
        result["mean_predicted"] = score.mean()
    return {k: round(float(v), 4) for k, v in result.items()}


def bootstrap_auc(groups, y, score, other=None, rounds=500):
    """95% interval for AUC, or for the AUC difference if `other` is given.

    Resamples whole customers, because one customer can appear on several dates.
    """
    rng = np.random.default_rng(0)
    y, score = np.asarray(y), np.asarray(score)
    rows = list(pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).indices.values())
    values = []
    for _ in range(rounds):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        if 0 < y[i].sum() < len(i):
            value = roc_auc_score(y[i], score[i])
            values.append(value - roc_auc_score(y[i], np.asarray(other)[i]) if other is not None else value)
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def evaluate(snapshots: dict, horizon_days: int, rule_column: str, n_test=1, n_validation=1) -> dict:
    """Pick a model on the validation period, then measure once on the later test period.

    `rule_column` is the simple rule to beat: the longer since last activity, the riskier.
    """
    dates = split_dates(snapshots, horizon_days, n_test, n_validation)
    x_fit, y_fit = stack(snapshots, dates["fit"])
    x_val, y_val = stack(snapshots, dates["validation"])
    x_train, y_train = stack(snapshots, dates["train"])
    x_test, y_test = stack(snapshots, dates["test"])
    for name, y in (("fit", y_fit), ("validation", y_val), ("test", y_test)):
        if y.nunique() < 2:
            raise ValueError(f"The {name} period has no churners, or only churners. Create more data.")

    validation = {name: round(float(roc_auc_score(y_val, m.fit(x_fit, y_fit).predict_proba(x_val)[:, 1])), 4)
                  for name, m in candidates().items()}
    selected = max(validation, key=validation.get)

    scores = {"rule": x_test[rule_column].to_numpy()}
    for name, model in candidates().items():
        scores[name] = model.fit(x_train, y_train).predict_proba(x_test)[:, 1]
    results = {name: score_metrics(y_test, s, name != "rule") for name, s in scores.items()}
    for name, s in scores.items():
        results[name]["roc_auc_95ci"] = bootstrap_auc(x_test.index, y_test, s)

    return {
        "horizon_days": horizon_days,
        "rule": rule_column,
        "periods": {k: [str(v[0].date()), str(v[-1].date()), len(v)] for k, v in dates.items()},
        "train_rows": len(y_train), "train_churn_rate": round(float(y_train.mean()), 4),
        "test_rows": len(y_test), "test_customers": int(x_test.index.nunique()),
        "test_churners": int(y_test.sum()), "test_churn_rate": round(float(y_test.mean()), 4),
        "validation_auc": validation, "selected": selected,
        "auc_gain_over_rule_95ci": bootstrap_auc(x_test.index, y_test, scores[selected], scores["rule"]),
        "test": results,
    }


def format_report(r: dict) -> str:
    p = r["periods"]
    lines = [
        f"Train: snapshots {p['train'][0]} to {p['train'][1]}, {r['train_rows']:,} rows, "
        f"{r['train_churn_rate']:.1%} churn",
        f"Test:  snapshots {p['test'][0]} to {p['test'][1]}, {r['test_rows']:,} rows, "
        f"{r['test_churners']:,} churned ({r['test_churn_rate']:.1%})",
        "",
        f"{'':22}{'AUC':>7}{'95% interval':>17}{'Avg prec':>10}{'Top-10% precision':>19}{'Lift':>7}",
    ]
    for name, m in r["test"].items():
        label = f"rule: {r['rule']}" if name == "rule" else name
        low, high = m["roc_auc_95ci"]
        lines.append(f"{label:22}{m['roc_auc']:>7.3f}{f'{low:.3f} to {high:.3f}':>17}"
                     f"{m['average_precision']:>10.3f}{m['precision_top_10pct']:>19.1%}{m['lift_top_10pct']:>7.2f}")
    low, high = r["auc_gain_over_rule_95ci"]
    lines += ["", f"Chosen on validation data: {r['selected']} "
                  f"(AUC gain over the rule, 95% interval: {low:+.3f} to {high:+.3f})"]
    return "\n".join(lines)
