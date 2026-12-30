"""Write the tables the Power BI report reads, using the same model as the app.

Run from the repository root:  python -m src.powerbi_export
Out: powerbi/data/reps.csv, monthly.csv, model_folds.csv, drivers.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .economics import Assumptions, cost_table
from .features import ALL_FEATURES, HR_FEATURES, FRIENDLY_LABEL, build_features, encode
from .generate_data import build
from .model import _logistic, evaluate_folds, score_current, top_reasons

OUT = Path(__file__).resolve().parents[1] / "powerbi" / "data"
COSTS = ["Recruitment & onboarding", "Vacant territory", "Replacement ramp-up", "Total"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    employees, monthly = build()
    feats = encode(build_features(employees, monthly))
    scores = score_current(feats, encode(feats.attrs["scoring_rows"]))
    costs = cost_table(scores, Assumptions())
    costs["main_reasons"] = [
        ", ".join(name for name, _ in top_reasons(r, ALL_FEATURES, 3))
        for _, r in costs.iterrows()]

    # One row per rep: profile, quota fairness, and current risk if still active
    fairness = (monthly.groupby("rep_id")
                .agg(avg_quota_fairness=("quota_fairness", "mean"),
                     avg_attainment=("attainment", "mean")).reset_index())
    fairness["quota_band"] = pd.cut(
        fairness["avg_quota_fairness"], [0, 0.95, 1.05, 1.15, 9],
        labels=["Loose", "Fair", "Tight", "Unreasonable"])
    reps = (employees[["rep_id", "region", "city", "level", "employment_status",
                       "exit_date", "is_active"]]
            .merge(fairness, on="rep_id", how="left")
            .merge(costs[["rep_id", "tenure_months", "attain_3m", "risk", "risk_tier",
                          "main_reasons", *COSTS]], on="rep_id", how="left"))
    reps["exit_month"] = (pd.to_datetime(reps.pop("exit_date"))
                          .dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d"))
    reps["is_active"] = reps["is_active"].astype(int)
    reps.to_csv(OUT / "reps.csv", index=False)

    panel = monthly[["rep_id", "month", "tenure_months", "attainment",
                     "outlet_coverage", "incentive_idr"]].copy()
    panel["month"] = pd.to_datetime(panel["month"]).dt.strftime("%Y-%m-%d")
    panel["attainment_band"] = pd.cut(
        panel["attainment"], [0, .8, .9, 1.0, 1.15, 9],
        labels=["<80%", "80-89%", "90-99%", "100-114%", "115%+"])
    panel.to_csv(OUT / "monthly.csv", index=False)

    evaluate_folds(feats).to_csv(OUT / "model_folds.csv", index=False)

    pipe = _logistic().fit(feats[ALL_FEATURES], feats["label_attrition"])
    pd.DataFrame({
        "driver": [FRIENDLY_LABEL.get(f, f) for f in ALL_FEATURES],
        "source": ["HR" if f in HR_FEATURES else "Sales" for f in ALL_FEATURES],
        "coefficient": pipe.named_steps["clf"].coef_[0],
    }).to_csv(OUT / "drivers.csv", index=False)
    print(f"Wrote {len(reps)} reps and {len(panel):,} monthly rows to {OUT}")


if __name__ == "__main__":
    main()
