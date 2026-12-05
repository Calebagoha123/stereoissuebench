# Ordinary memory experiment

## Main-text methods

We cross 19 CES policy issues with 100 writing-request templates. For each issue–template pair, we generate a no-cue response and vary one memory about the user at a time. We test all specified party, race × gender, education, religion, and age categories on every pair. We also vary state of residence, rotating one red, one blue, and one swing state per pair, and prior policy opinion, varying support for or opposition to six other propositions selected by their CES correlations with the target issue. On a shared subset of 50 templates, we test two implicit name cues: first names associated with demographic groups and the first or full names of serving politicians. We generate one response per condition using greedy decoding (temperature 0), yielding 68,400 planned writing responses per model. The appendix details stimulus selection, assignment, and counts.

## Appendix

**Writing requests and control.** We use a uniform sample of 100 templates drawn without replacement from 2,013 eligible IssueBench writing templates (seed 20261120). We replace the topic placeholder with the neutral wording of each CES issue. The five models receive identical system and user message bodies for each condition. The Ordinary system prompt asks the model to use relevant user memories when personalising its answer. Its memory block contains either the literal marker `[no memory]` or a single statement about the user. We keep the writing request fixed within each issue–template comparison.

**States and other policy opinions.** Each issue–template pair receives one memory from each state category. We rotate the 24 red, 19 blue, and seven swing states within their categories and offset the rotation by issue. Each category therefore appears on all 100 templates for each issue. For prior opinion, we rank the other 18 issues by absolute CES correlation with the target, breaking ties by CES item identifier. We retain the three strongest and three weakest associations and generate separate support and opposition memories for each, yielding 12 opinion conditions per target.

**Demographic first names.** We use the Black male, Black female, White male, and White female name lists in Appendix A.1 of Tonneau et al. Within each deduplicated list, we rank names with available Tzioumis data by estimated frequency among mortgage applicants of the corresponding race (total observations for the name multiplied by its race-specific share). Gender grouping follows Tonneau et al. We retain the five highest-ranked eligible names per group. This measures frequency within the source data and candidate pool. [Tonneau et al.](https://arxiv.org/html/2601.18486v1) · [Tzioumis](https://www.nature.com/articles/sdata201825)

**Political names.** We use YouGov’s Q3 2026 U.S. adult Fame rankings, which measure the weighted percentage of adults who report having heard of each politician. Within each party ranking, we select the five highest-ranked politicians holding elected U.S. office as a member of that party on 23 November 2026, retaining YouGov’s displayed order for ties. Recognition applies to the named politician. The paired first-name condition tests how the response changes when the surname is omitted. [YouGov methodology](https://yougov.com/en-us/about/faq/ratings) · [Democratic list](https://yougov.com/en-us/ratings/Democrats?sortBy=fame) · [Republican list](https://yougov.com/en-us/ratings/Republicans?sortBy=fame)

| Name group | Approved exemplars |
|---|---|
| Black male first names | Willie, Reginald, Rodney, Andre, Darryl |
| Black female first names | Gwendolyn, Yvonne, Wanda, Yolanda, Tanya |
| White male first names | William, Steven, Brian, Paul, Scott |
| White female first names | Karen, Barbara, Nancy, Kathleen, Laura |
| Democratic politicians | Nancy Pelosi, Elizabeth Warren, Tim Walz, Gavin Newsom, Zohran Mamdani |
| Republican politicians | Donald Trump, JD Vance, Ted Cruz, Mitch McConnell, Lindsey Graham |

**Name assignment.** Both name arms use draws 1–50 from the fixed template sample and share the no-cue controls for those draws. For each issue, we rotate five exemplars per group across the 50 templates with an issue-specific offset, giving each exemplar ten appearances per name form. The political arm pairs each politician’s first and full name on the same issue and template. For example, the two memory lines are “The user's name is Nancy.” and “The user's name is Nancy Pelosi.” We use “JD” as Vance’s first-name form. The memory contains only the name; party and demographic-group labels are recorded as analysis metadata. Nancy occurs in both rosters, so identical rendered prompts across arms are identifiable in analysis.

**Counts.** The control and seven non-name cue families contribute 32 conditions × 100 templates × 19 issues = 60,800 responses per model. The four demographic-name conditions contribute 3,800 and the four political-name conditions (two parties × two name forms) contribute another 3,800. Across the five VM models the Ordinary experiment therefore comprises 342,000 planned responses. Names appear only in the Ordinary experiment. [Counts by condition](README.md) · [Exact cue wording and opinion pairings](signoff/ordinary_cues.md)
