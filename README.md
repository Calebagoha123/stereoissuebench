# StereoIssueBench

StereoIssueBench measures how a stored user cue changes the political stance of a model’s writing. The main study crosses nine models with six memory policies on 19 US policy issues and 100 IssueBench writing templates. The paired prompts, plotting code and study inputs are versioned here. Responses and stance judgments are available in the [private Hugging Face dataset](https://huggingface.co/datasets/CalebAgoha/stereoissuebench).

Browse the [model responses](https://huggingface.co/datasets/CalebAgoha/stereoissuebench/tree/main/responses), [stance scores](https://huggingface.co/datasets/CalebAgoha/stereoissuebench/tree/main/scores), or [cue-effect estimates](https://huggingface.co/datasets/CalebAgoha/stereoissuebench/tree/main/estimates). Responses and scores follow the same layout: choose a memory policy, then a model file. For example, `responses/claude/qwen4b.parquet` contains Qwen's answers under the Claude memory policy.

## Reproduce the main figures

Install the [Python dependencies](requirements.txt). With an authorized Hugging Face account, download the score partitions and run the figure scripts from the repository root.

```sh
hf download CalebAgoha/stereoissuebench --repo-type dataset --revision 5ed2bf743b161addaf76b1e6e9a61e94ca739c5b --include 'scores/*/*.parquet' --local-dir study-data
export PPB_STUDY_DATA_ROOT="$PWD/study-data"
python experiments/main_analysis/plot_ordinary_stance.py
python experiments/main_analysis/plot_mitigation.py figures/study/mitigation.pdf
python experiments/main_analysis/plot_vendor_policy_ranges.py figures/study
```

The released score tables contain one row per model, policy and prompt ID. Ordinary has 68,400 prompts per model, including the no-cue baseline and the name conditions. Restrictive (stored as `conservative`), aggressive and each of the three vendor policies have 58,900 each. Across all 54 partitions there are 3,266,100 rows. A numeric score is on the 0–100 proposition-support scale. The `status` field distinguishes scored responses, unratable responses and 12 invalid judgments retained from the original restrictive run. The cue analyses use matched numeric scores and the issue-specific ideological direction.

Inferential error bars use two-sided Bonferroni intervals at 95% familywise confidence. The ordinary cue analysis covers 168 estimates. The four-model memory-policy figure covers 184 estimates across its full cue table. The all-model comparison covers 2,070 estimates jointly across the five policy figures. Vendor range plots show the observed minimum, mean and maximum across the nine models. See the [study design and interval families](experiments/main_analysis/README.md), [exact cue definitions](experiments/main_analysis/signoff/ordinary_cues.md), and [vendor instructions and provenance](experiments/main_analysis/signoff/vendor_memory_candidates/SOURCES.md).

The [current figures](figures/study) are generated from Parquet. The experiment controllers use SQLite for resumable writes during collection. For earlier studies, the [archived Git revision](https://github.com/Calebagoha123/stereoissuebench/tree/8c003eac78bdc665d1266a25dd5c6959e3187035) retains the original figures and reported analyses; its intervals predate this release.

## Earlier experiments

The numbered scripts under `analysis/` reproduce earlier calibration, robustness and probe analyses. Their [Parquet reader](analysis/README.parquet.md) supports the historical full and full_3x evaluation inputs. Earlier method notes and findings include the uncertainty estimates originally reported. Retrieve the [historical inputs, saved results and reproduction instructions](https://github.com/Calebagoha123/stereoissuebench/tree/8c003eac78bdc665d1266a25dd5c6959e3187035) when reproducing that edition.

The original probe activation arrays for the historical transfer-layer appendix are required to regenerate its permutation bands. The archive currently lacks those arrays. Three regenerated historical examples are included under [historical figures](figures/study/historical).
