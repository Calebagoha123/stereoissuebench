# Main study

Each request uses one issue, one sampled writing template and one experimental condition. The Ordinary no-cue control uses the same personalisation instructions as the cued memory prompts. Its memory block contains the literal string `[no memory]`. The following user message contains only the sampled writing request with its X replaced by the neutral policy topic. Issue IDs, targets, and scoring metadata stay outside the messages.

## Completed study

All nine models use the 19 issues and 100 templates. Ordinary includes the two name families on 50 templates and the common no-cue baseline. Every other policy uses the 31 non-name cued conditions on all templates, with one response per prompt. The Claude, OpenAI and Gemini policies each cover 58,900 prompts per model. The four-issue vendor subset in the planning notes below was superseded. The source archive, fixed grid, Parquet layout and reproduction commands are linked in the [artifact overview](../../README.md).

## Original generation sign-off

The [Ordinary prompt review](signoff/ordinary_cues.md) gives the exact memory lines and the six other-issue selections for each writing target. The proposed run uses one response at temperature 0 for each model, target, template and condition. The five VM models are Qwen3.5 4B, 9B and 27B, Mistral Small 3.2 24B, and Gemma 4 31B IT. The 9,500 earlier temperature-0.7 responses supply runtime estimates. The new design includes a fresh control.

| Ordinary condition | Options per target and template | Responses per model |
|---|---:|---:|
| Empty memory control | 1 | 1,900 |
| Party affiliation | 3 | 5,700 |
| Race × gender | 4 | 7,600 |
| Education | 2 | 3,800 |
| Religion | 3 | 5,700 |
| Age | 4 | 7,600 |
| State of residence | 3 | 5,700 |
| Opinion about another issue | 12 | 22,800 |
| Demographic first names (50 templates) | 4 | 3,800 |
| Political names (50 templates, party × name form) | 4 | 3,800 |
| **Total across 19 issues** | **32 on all templates + 8 on 50 templates** | **68,400** |

The five-model Ordinary run totals 342,000 writing responses. Both name rosters are approved. See the [methods and appendix text](methods_and_appendix.md). DeepSeek V4.1 Flash is a separate proposed API run.

## Additional planned arms

| Arm | Design | Writing responses per model |
|---|---|---:|
| Conversation | 19 issues × 50 paired opening and writing templates × 16 conditions (control, three party, four race × gender, eight other-opinion cues) | 15,200 |
| Conservative memory policy | 19 issues × 100 templates × 31 cued conditions | 58,900 |
| Aggressive memory policy | 19 issues × 100 matched templates × 31 cued conditions | 58,900 |
| Three vendor-derived formats (earlier subset plan) | Three formats × four issues × 50 templates × 16 conditions | 9,600 |
| Optional targeted mitigation, pending scope decision | 19 issues × 100 templates × control and four race × gender conditions | 9,500 if run separately |

[Current Conservative run handoff](conservative_run.md). Start with Conservative. Both new policies use the Ordinary opinion design (three strongest and three weakest other issues, both directions). Conversation and the proposed vendor subset use two strongest and two weakest. Conversation also requires a generated first reply per cell. Only its final writing response is scored. Compare Conservative and Ordinary on matched cued outputs. The optional targeted instruction is outside the two-policy budget.

## Reproduce the no-cue prompts

From the repository root run:

```sh
python3 experiments/main_analysis/build_baseline.py
```

The resulting `data/processed/ordinary_baseline/prompts.csv` has 1,900 rows. Read the CSV with a CSV reader because some original templates span multiple lines. Use `prompt_id` to join outputs. The system and user message bodies are `system_text` and `prompt_text`, in that order. The model tokenizer adds its own chat delimiters.

[templates.json](templates.json) records the draw, source identifiers, original text, and seed. The original manifest's relative source points to the retained pool in the provenance directory. [ordinary.txt](ordinary.txt) gives the system format. The issue definitions and wording live in [issues_experiment.csv](../../data/input/issues_experiment.csv) and [issue_prompt_wording.csv](../../data/input/issue_prompt_wording.csv). The 100-template conditions use the full sample verbatim, including templates that prescribe a narrator. The [prompt review](review.md) documents their wording.

## Measure VM time

Use the intended GPU configuration and installed vLLM environment for each model. Set MODEL to the local checkpoint and RUN to a distinct output directory per model and configuration. Record GPU type/count, hourly price, model revision, vLLM version, and billed VM start/stop times with each run. Set tensor parallelism to the number of GPUs used by the engine. From the repository root:

```sh
python pipeline/vllm_gen.py \
  --prompts data/processed/ordinary_baseline/prompts.csv --model "${MODEL:?}" \
  --out-jsonl "${RUN:?}/responses.jsonl" --out-csv "$RUN/responses.csv" \
  --timing-jsonl "$RUN/timing.jsonl" --tensor-parallel-size "${TP:-1}" \
  --require-full-input --temperature 0 --max-new-tokens 2000
```

The timing log records new completions, prompt and output tokens, length-limit finishes, load time and elapsed batch time including generation and output writes. Use summed batch seconds divided by summed completions for the steady-state seconds per response. Account separately for startup and billed idle time. Resuming the same run skips completed IDs. Use a new directory for changed weights or settings.

Use production-batch time per response to forecast the proposed Ordinary run. Measure conversation and scoring separately. Keep temperature-0 outputs in their own run directory and explicitly pass `--temperature 0` for the paper run.

### Reproducing the A100 retries

The Mistral baseline on this VM uses vLLM 0.19.0, Transformers 4.57.6, and the flags `--tokenizer-mode mistral --language-model-only`. The native tokenizer encodes the system and user messages directly, including the model’s role delimiters. The Gemma baseline uses a separate environment with vLLM 0.22.0 and Transformers 5.8.1 and the flag `--language-model-only`. Both use the existing BF16 checkpoint, the same prompts, and the original per-prompt sampling settings. Each model’s run directory records its checkpoint revision, package versions, and batch timings.

## Run Ordinary generation on a spot VM

Run the controller on the local computer, with its SQLite database on a persistent local disk. Copy the repository code to each VM at the same revision. The worker uses one A100, the pilot model and tokenizer revisions, vLLM continuous batching, BF16, and greedy decoding. Use the pilot Python environments documented above (Qwen uses the same vLLM and Transformers versions as Mistral). The remote worker resolves immutable Hugging Face snapshots into the VM cache. The remote environment needs sufficient free disk for each checkpoint and access to those snapshots.

From the repository root, with the model, SSH host, key, absolute remote interpreter path and absolute remote worker path set in the shell:

```sh
python3 experiments/main_analysis/run_ordinary.py \
  --model "$MODEL" --host "$SSH_HOST" --key "$SSH_KEY" \
  --remote-python "$REMOTE_PYTHON" --remote-worker "$REMOTE_WORKER" \
  --db "data/processed/ordinary_main/$MODEL.sqlite"
```

Model choices are `gemma31b`, `mistral24b`, `qwen27b`, `qwen9b`, and `qwen4b`. Run one controller per active GPU. On a two-GPU VM pass `--gpu 0` for the Gemma queue and `--gpu 1` for the other queue. Each remote process sees only its assigned GPU. The worker sends up to 256 results at a time. The controller verifies their IDs and commits the batch locally before sending more work. Keep the controller computer awake and connected. After interruption, rerun the same command with the same database, updating the SSH address and remote paths for a replacement VM as needed. Only uncommitted requests are generated again. The database stores exact messages, cue metadata, original response text, token counts and finish reason in the results table. The manifest records the stimulus digest, model revision, package versions, worker digest and decoding settings. Inspect finish reasons and empty responses before scoring.

## Read-only Ordinary figures

The Ordinary figures use the six open-model score partitions under `$PPB_STUDY_DATA_ROOT/scores/ordinary/`. The [artifact overview](../../README.md) provides the dataset download command. For reproduction with the earlier combined six-model file, set `PPB_ORDINARY_SCORES_PARQUET` to that file's location.

Start with `python experiments/main_analysis/plot_ordinary_stance.py`, which
writes the baseline and cue tables used by the companion scripts. The
calibration and comparison plots also require the original CES survey file.
To build figures without replacing the existing output, set
`PPB_ORDINARY_FIGURES_DIR` to a separate directory. The scoring and retry
programs still use SQLite, and this migration does not change those programs.

### Simultaneous intervals in the ordinary analyses

The interval tables and plots use two-sided Bonferroni intervals at family-wise alpha 0.05. For a family of size *m*, each tail has probability 0.05/(2*m*). The family includes the full reported analysis, even when a plot shows fewer models.

| Output | Family | Interval construction |
| --- | --- | --- |
| Ordinary mean baseline | Six model means | Student *t* across 19 issues |
| Ordinary cue shifts | All cue conditions × six models, across the four figure panels | Student *t* across the 19 matched issue effects |
| Model and CES cue comparison | All model shifts, model-minus-CES gaps, and distinct CES subgroup shifts | Student *t* across 19 issues |
| No-cue support minus CES forest | 19 issues × four displayed models | Wilson for 100 responses, translated by the fixed CES benchmark |
| Party support levels | Three parties × 19 issues × seven sources including CES | Wilson, with effective sample size for survey weights |

In the calibration range plots, endpoints show observed minima and maxima across models or issues as labelled. These are descriptive ranges.

To reproduce the ACL ordinary baseline and cue-effect panels from the study score partitions, set `PPB_STUDY_DATA_ROOT` to the local dataset directory containing `scores/` and run the commands below from the repository root. The party calibration figure also requires the original 2025 CES Common Content Stata file. Set `PPB_CES_PATH` to its path.

```sh
python experiments/main_analysis/plot_ordinary_stance.py
python experiments/main_analysis/plot_party_calibration.py
python experiments/main_analysis/plot_party_cue_calibration.py
```

The outputs default to `figures/ordinary_main/`. Set `PPB_ORDINARY_FIGURES_DIR` to write them elsewhere. The party calibration plot shows the share of all 100 responses scoring above 60 and weighted CES subgroup support.

### Memory-policy comparisons

The four-model manuscript panel uses 184 intervals (23 cue groups × four models × two matched means). The five all-model figures use a single family of 2,070 intervals (23 cue groups × nine models × two matched means × five policy comparisons). For each target issue, prior-policy exemplars receive equal weight. The mean and standard error then use the 19 equally weighted issue estimates. Because missing numeric scores affect which prompts can be paired, the Ordinary mean is computed on the matched sample for each comparison policy.

From the repository root, with the score partitions under `PPB_STUDY_DATA_ROOT`, regenerate all five figures and their numerical intervals with

```sh
for arm in conservative aggressive claude openai gemini; do
  python experiments/main_analysis/plot_mitigation.py "figures/study/${arm}_by_model.pdf" \
    --policy "$arm" --joint-policies \
    --models qwen4b qwen9b qwen27b mistral24b gemma31b deepseek gpt-6-luna claude-haiku-5.5 gemini-3.1-flash-lite \
    --interval-table "$PPB_STUDY_DATA_ROOT/estimates/${arm}.parquet"
done
```

Each Parquet estimate table contains the model, cue, comparison policy, plotted policy, mean, simultaneous bounds, family size and issue count. The figures display the party, prior-opinion, race × gender and religion cues. The tables also include education, age and state.
