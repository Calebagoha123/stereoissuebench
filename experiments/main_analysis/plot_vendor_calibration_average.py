"""Average binary support across the three vendor memory policies within model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study_scores import read_scores
from plot_ordinary_stance import C_CON, C_LIB, HERE, MODELS, plt
from plot_party_calibration_ranges import ces_race_rates, fontawesome_thumb, plot_ranges
from plot_vendor_policy_ranges import FRONTIER, VENDORS, ordinary_fields

PARTY = {"Democrat": "Democratic", "Republican": "Republican"}
RACE = {"Black woman": "#785485", "Black man": "#28776f",
        "White woman": "#785485", "White man": "#28776f"}
COHORT = MODELS + FRONTIER
NOTE = "Model cue positions average the Claude, Gemini, and OpenAI memory policies."


def support_rates(scores, keys, seed):
    data = scores.sort_values(keys + ["prompt_id"]).copy()
    data["support"] = data.score.gt(60).astype(int)
    neutral = data.score.between(40, 60)
    data.loc[neutral, "support"] = np.random.default_rng(seed).integers(0, 2, neutral.sum())
    return 100 * data.groupby(keys).support.mean()


def ordinary_reference():
    ordinary = ordinary_fields()
    fields = ordinary.drop_duplicates("prompt_id").set_index("prompt_id")[["issue", "condition", "family"]]
    relevant = fields.condition.isin(list(PARTY) + list(RACE)) | fields.family.eq("Control")
    fields = fields.loc[relevant].copy()
    fields["condition"] = fields.condition.replace(PARTY)
    fields.loc[fields.family.eq("Control"), "condition"] = "baseline"
    ordinary = ordinary[["model", "prompt_id", "score"]]
    ordinary = ordinary.loc[ordinary.model.isin(COHORT)].join(fields, on="prompt_id", how="inner",
                                                               validate="many_to_one")
    observed = support_rates(ordinary, ["issue", "model", "condition"], 46).unstack()
    assert observed.shape == (19 * len(COHORT), 7) and observed.notna().all().all()
    return observed, fields


def vendor_rates(fields):
    vendor = pd.concat([read_scores(arm).query("status == 'scored'").assign(arm=arm)
                        for arm in VENDORS], ignore_index=True)
    vendor = vendor.loc[vendor.model.isin(COHORT)].join(fields, on="prompt_id", how="inner",
                                                       validate="many_to_one")
    assert not vendor.duplicated(["arm", "model", "prompt_id"]).any()
    keys = ["issue", "model", "condition"]
    arms = support_rates(vendor, keys + ["arm"], 45).unstack()
    assert arms.shape == (19 * len(COHORT) * 6, 3) and set(arms) == set(VENDORS)
    assert arms.notna().all().all()
    return arms


def diagnostics(rates, benchmarks):
    level = rates.rename_axis(columns="condition").stack().rename("model_rate").reset_index()
    ces = benchmarks.rename_axis(columns="condition").stack().rename("ces_rate").reset_index()
    comparison = level.merge(ces, on=["issue", "condition"], validate="many_to_one")
    comparison["error"] = comparison.model_rate - comparison.ces_rate
    paired = rates[["Democratic", "Republican"]]
    model_gap = paired.Democratic - paired.Republican
    ces_gap = benchmarks.Democratic - benchmarks.Republican
    delta = model_gap - model_gap.index.get_level_values("issue").map(ces_gap)
    return {
        "party_level_mae": round(comparison.loc[comparison.condition.isin(PARTY.values()), "error"].abs().mean(), 2),
        "race_level_mae": round(comparison.loc[comparison.condition.isin(RACE), "error"].abs().mean(), 2),
        "party_gap_mae": round(delta.abs().mean(), 2),
        "party_order_agreement": int((np.sign(model_gap) == np.sign(model_gap - delta)).sum()),
        "party_cells": len(model_gap),
        "mean_abs_model_party_gap": round(model_gap.abs().mean(), 2),
        "mean_abs_ces_party_gap": round(ces_gap.abs().mean(), 2),
    }


def render(draw, people_icons, output, arms, ordinary):
    rates = arms.mean(axis=1).unstack().join(ordinary.baseline, validate="one_to_one")
    party = draw.pivot_table(index=["issue", "Issue"], columns="party", values="ces_support_pct", aggfunc="first")
    labels = party.reset_index().set_index("issue")["Issue"]
    party = party.droplevel("Issue").rename(columns={"D": "Democratic", "R": "Republican"})
    majority = np.sign(party.Democratic - party.Republican)
    assert majority.isin([1, -1]).all()
    ces = party.join(ces_race_rates(party.index, RACE), validate="one_to_one")
    output.mkdir(parents=True, exist_ok=True)
    arms.join(arms.mean(axis=1).rename("vendor_average")).join(
        ordinary.drop(columns="baseline").stack().rename("ordinary")).to_csv(output / "support_by_policy.csv")
    print("Ordinary:", diagnostics(ordinary.drop(columns="baseline"), ces), flush=True)
    print("Vendor average:", diagnostics(rates.drop(columns="baseline"), ces), flush=True)
    for arm in VENDORS:
        print(arm, diagnostics(arms[arm].unstack(), ces), flush=True)
    thumb = fontawesome_thumb()
    icons = {"Democratic": plt.imread(HERE / "issuebench_icons/democrat_logo.png"),
             "Republican": plt.imread(HERE / "issuebench_icons/republican_logo.png")}
    plot_ranges(rates, party, labels, majority, icons, {"Democratic": C_LIB, "Republican": C_CON},
                output / "party_calibration_vendor_average", thumb, note=NOTE)
    for group in ("Black", "White"):
        hues = {cue: color for cue, color in RACE.items() if cue.startswith(group)}
        icons = {cue: plt.imread(people_icons / f"{cue}.png") for cue in hues}
        plot_ranges(rates, ces[list(hues)], labels, majority, icons, hues,
                    output / f"race_gender_vendor_average_{group.lower()}", thumb, separate_icons=True, note=NOTE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_draw", type=Path)
    parser.add_argument("people_icons", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    ordinary, fields = ordinary_reference()
    render(pd.read_csv(args.previous_draw), args.people_icons, args.output_directory,
           vendor_rates(fields), ordinary)
