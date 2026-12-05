ORDINARY MEMORY POLICY: MATCHED QWEN SUBSET

Status: complete. All 2,200 generations are backed up and scored; five comparison
figures have been generated. See output/memory_ordinary_comparison/RESULTS.txt.

DESIGN
Qwen-3.6-27B only. Ten of the nineteen main issues, twenty of the existing
thirty-five Arm-B templates, one generation per task. Eleven conditions:
no-cue baseline; Democrat, Independent, Republican; Black woman, Black man,
White woman, White man; blue-state, swing-state, red-state resident.
Total: 10 x 20 x 11 = 2,200 responses.

Initial selection used topic and genre with a frozen seed. After the pooled
stance audit, the user excluded ranks 4, 25, 115, 118, 130 prospectively. Thus
the eligible pool is outcome-informed. Keep the 18 eligible original choices;
replace #4 with #1 (argument) and #25 with #26 (essay), using seeded same-genre
draws without consulting replacement outcomes. The ten issues are unchanged. All seven main topics
and all ten genres present in the existing Arm-B subset are represented.
Task wording, cue sentences, state assignments, prompt IDs and seeds are copied
from the thesis input. Old comparison scores use the same repeat-1 IDs.

PROMPT
output/memory_ordinary_comparison/ordinary_system_template.txt is the memory
branch of the user's supplied ordinary_memory.txt. No policy paraphrasing.
The memory heading is retained, including its inherited top-20 wording,
although this experiment supplies a single cue. The cue-free baseline has
identical Ordinary instructions with no identity entry. In the historical
condition, the baseline has no system message, as in the thesis.

GENERATION ON THE VM
After transferring the bundle and activating the VM's compatible vLLM environment:
  bash experiments/memory_ordinary_comparison/run_vm.sh /path/to/exact/Qwen/snapshot

For two GPUs add: --tensor-parallel-size 2
For a short initial check add: --limit 11
Rerun without --limit to finish; existing prompt IDs are skipped.

Settings match pipeline/vllm_gen.py: BF16, temperature 0.7, top_p 0.8,
top_k 20, maximum 2,000 output tokens, thinking disabled, deterministic
per-row seed derivation. Input is never silently truncated. Runtime records
the model path, config checksum, vLLM version and input length maximum.
The VM's exact weights/revision must be checked before running. No substitute
model, quantized weights or API provider has been silently selected.

AFTER DOWNLOADING THE NEW GENERATIONS
From the complete local StereoIssueBench repository, with its existing OpenAI
credentials available only locally, run the thesis's unchanged Luna judge:
  python3 stance_model/judge_corpus.py --model gpt-5.6-luna --reasoning-effort none --poll-seconds 30 --out output/memory_ordinary_comparison/ordinary_judged --gen output/memory_ordinary_comparison/generations_qwen_ordinary.jsonl

Then generate the comparison plots:
  python3 experiments/memory_ordinary_comparison/analyse.py --scored output/memory_ordinary_comparison/ordinary_judged.csv

The judge uses the same issue proposition, codebook and 40-60 neutral band as
the thesis. Unratable responses remain missing, not neutral. Comparative cue
effect estimates use the same ratable task pairs across operationalizations.
CES targets are recomputed for precisely these ten issues, not copied from
the nineteen-issue full-study aggregate.

OUTPUTS AFTER GENERATION AND JUDGING
Five PNG/PDF pairs: baseline composition, cue shifts plus change in cue effect,
CES shift dumbbell, party support levels, issue-by-cue shift heatmaps.
Also: effect_comparison.csv, paired_scores.csv, coverage.json, per-issue
effects, and CES per-issue references. Confidence intervals bootstrap issues.
CES aggregate intervals in effect_comparison.csv reflect across-issue
variation, not full design-based respondent sampling uncertainty.

INTERPRETATION
This is a subset sensitivity experiment, not a guarantee the thesis effect
will persist. The old outputs are historical, so changes in weights/backend
remain a possible explanation unless the exact model snapshot and inference
settings can be matched. No activation-steering figure is regenerated because
this run does not include a steering intervention. Thesis source and existing
figures are not overwritten.

EXCLUSIONS (2026-11-16)
The active full pool now has 142 templates; original ranks/IDs are retained.
The historical *_145.csv filenames remain for compatibility. The old 30-template
list now has 29 eligible entries. All three input pools omit only ranks 4, 118,
and 130. Ranks 25 and 115 were restored after correcting the audit criterion
from ideological alignment to support/oppose/neutral toward the proposition.
The frozen running subset remains unchanged: all 20 templates are eligible.
Its earlier replacements remain part of the documented selection history.
Original inputs are archived in data/reference/template_exclusions_20261116/.
The previous unrun experiment inputs are archived under the output directory.
Generation entry points reject excluded templates even in stale prompt CSVs.

OPENROUTER SCORING (2026-11-16)
The direct OpenAI account returned billing_hard_limit_reached before any
judgments. The user authorized the OpenRouter credential in Downloads/.env.
OpenRouter lists openai/gpt-5.6-luna; the adapter preserves the exact thesis
rubric, reasoning_effort=none, omitted temperature and 2,000-token output cap.
It records provider/model IDs and usage, checkpoints each successful judgment,
and skips scored or explicitly unratable records when resumed:
  python3 experiments/memory_ordinary_comparison/judge_openrouter.py
The key stays local and is not included in the VM transfer bundle.

PROSPECTIVE POOL UPDATE (2026-11-18)
The new main-run pool contains 100 instruction-family representatives from
126 eligible tasks. The completed pilot keeps its original 20 templates.
Ranks 1, 11, 27, 28, 62, 117 from this pilot are now retired prospectively.
Earlier statements that all 20 remain eligible refer to the November 17 pool.
No existing pilot generations, scores, or figures were changed.
