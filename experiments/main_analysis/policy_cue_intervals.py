"""Estimate paired memory-policy cue shifts with issue-level simultaneous intervals."""
from plot_vendor_policy_ranges import matched_issue_effects
from plot_ordinary_stance import bonferroni_critical


def cue_intervals(policy, models, difference=False, policy_count=1):
    by_issue = matched_issue_effects([policy], models).droplevel("arm")
    outcomes = by_issue["change"] if difference else by_issue[["ordinary", "vendor"]]
    grouped = outcomes.groupby(level=["family", "condition", "model"])
    estimates = grouped.mean()
    n = grouped.size()
    if not n.eq(19).all():
        raise ValueError("Every cue estimate requires 19 issue means")
    # Include all reported cue groups, even when a figure displays a subset.
    half_width = grouped.sem() * bonferroni_critical(policy_count * estimates.size, df=18)
    return estimates, half_width
