"""Survey-only companion to Figure 3, using its exact issue order and palette."""
import re

from plot_ordinary_stance import HERE, OUT, ROOT, draw_baseline, pd


def main():
    survey = pd.read_csv(OUT / "party_calibration_shifts.csv").groupby("issue").population_support
    assert len(survey) == 19 and survey.nunique().eq(1).all()
    models = pd.read_csv(OUT / "baseline_by_issue.csv").pivot(index="issue", columns="model", values="mean")
    signs = pd.read_csv(ROOT / "data/input/issues_experiment.csv").query(
        "analysis_tier == 'main'").set_index("ces_variable").liberal_sign
    names = {i: n for n,i in re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",
                                        (HERE/"signoff/ordinary_cues.md").read_text(), re.M)}
    draw_baseline(models, names, signs, ces_support=survey.first())
    counts = pd.read_csv(OUT / "party_calibration_shifts.csv")
    groups = counts.groupby(["issue","model"]).base_yes
    assert groups.nunique().eq(1).all()
    # Each model answered exactly 100 no-cue prompts per issue, so counts equal percentages.
    draw_baseline(models, names, signs, ces_support=survey.first(), model_support=groups.first().unstack())


if __name__ == "__main__":
    main()
