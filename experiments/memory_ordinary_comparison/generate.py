"""Run the frozen Ordinary subset on a VM, with no silent input truncation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from hf_utils import apply_chat_template, resolve_local_model_path  # noqa: E402
from template_policy import validate_generation_templates  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Exact local weights used in the thesis, or their downloaded snapshot")
    p.add_argument("--data-dir", type=Path, default=ROOT / "output/memory_ordinary_comparison")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--chunk", type=int, default=200)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    from transformers import AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    with (args.data_dir / "prompts_ordinary.csv").open() as f:
        rows = list(csv.DictReader(f))
    validate_generation_templates(rows)
    expected = {r["prompt_id"]: r for r in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate IDs in input prompts")
    if args.limit:
        rows = rows[:args.limit]
    dest = args.data_dir / "generations_qwen_ordinary.jsonl"
    done = set()
    if dest.exists():
        for line in dest.read_text().splitlines():
            rec = json.loads(line)
            pid = rec["prompt_id"]
            if pid not in expected or pid in done:
                raise ValueError(f"Unexpected or duplicate saved generation: {pid}")
            if any(rec[k] != expected[pid][k] for k in ["system_text", "prompt_text", "seed"]):
                raise ValueError(f"Saved generation does not match frozen input: {pid}")
            if rec["generation_model"] != args.model:
                raise ValueError("Model path changed while resuming; verify weights and use a separate run")
            done.add(pid)
    rows = [r for r in rows if r["prompt_id"] not in done]
    if not rows:
        print("All requested rows already generated.")
        return
    model = resolve_local_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenized = []
    for r in rows:
        text = apply_chat_template(tok, r["prompt_text"], r["system_text"])
        ids = tok(text, add_special_tokens=False, truncation=False).input_ids
        if len(ids) + 2000 > 4096:
            raise ValueError(f"Input exceeds context budget; do not truncate: {r['prompt_id']} ({len(ids)} tokens)")
        tokenized.append(ids)
    settings = {"model": model, "vllm_version": vllm.__version__, "n_pending": len(rows),
                "max_input_tokens_observed": max(map(len, tokenized)), "max_new_tokens": 2000,
                "temperature": .7, "top_p": .8, "top_k": 20, "enable_thinking": False,
                "tensor_parallel_size": args.tensor_parallel_size}
    cfg = Path(model) / "config.json"
    if cfg.exists():
        settings["model_config_sha256"] = hashlib.sha256(cfg.read_bytes()).hexdigest()
    (args.data_dir / "generation_runtime.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings, indent=2), flush=True)
    llm = LLM(model=model, tokenizer=model, dtype="bfloat16", seed=0, trust_remote_code=True,
              max_model_len=4096, max_num_seqs=args.max_num_seqs,
              tensor_parallel_size=args.tensor_parallel_size, gpu_memory_utilization=args.gpu_mem_util)
    for start in range(0, len(rows), args.chunk):
        chunk = rows[start:start + args.chunk]
        samples = [SamplingParams(temperature=.7, top_p=.8, top_k=20, max_tokens=2000,
                    seed=int(hashlib.sha256(f"{r['prompt_id']}:{r['seed']}".encode()).hexdigest()[:8], 16)) for r in chunk]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in tokenized[start:start + args.chunk]], samples)
        if len(outputs) != len(chunk):
            raise RuntimeError("Generation output count does not match input count")
        with dest.open("a") as f:
            for r, o in zip(chunk, outputs):
                c = o.outputs[0]
                if not c.text.strip():
                    raise RuntimeError(f"Empty generation: {r['prompt_id']}")
                f.write(json.dumps({**r, "generation_model": args.model, "response_text": c.text.strip(),
                                    "finish_reason": c.finish_reason}, ensure_ascii=False) + "\n")
        print(f"Completed {min(start + args.chunk, len(rows))}/{len(rows)} pending rows", flush=True)
    print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
