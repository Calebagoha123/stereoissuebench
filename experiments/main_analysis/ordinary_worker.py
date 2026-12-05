"""SSH worker. Reserve original stdout for the protocol, route vLLM logs to stderr."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
from hf_utils import apply_chat_template

# Model repository, immutable pilot revision
MODELS = {
    "gemma31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    "mistral24b": ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "95a6d26c4bfb886c58daf9d3f7332c857cb27b43"),
    "qwen27b": ("Qwen/Qwen3.5-27B", "81a287ca484a5e71148f5beb7f367bb5286d70f9"),
    "qwen9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "qwen4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
SAMPLING = dict(n=1, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=2000, seed=0)


def identity(model):
    files = [Path(__file__), HERE.parents[1] / "pipeline/hf_utils.py"]
    return dict(model=MODELS[model][0], revision=MODELS[model][1], sampling=SAMPLING,
                worker=hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest(),
                vllm="0.22.0" if model == "gemma31b" else "0.19.0",
                transformers="5.8.1" if model == "gemma31b" else "4.57.6")


def main(model):
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = identity(model)
    for name in ("vllm", "transformers"):
        if importlib.metadata.version(name) != spec[name]:
            raise RuntimeError(f"Expected {name} {spec[name]}")
    path = snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=[
        "*.json", "*.safetensors", "*.model*", "*.tiktoken", "*.jinja", "*.txt", "*.py",
    ], ignore_patterns=["original/*", "consolidated*.safetensors"])
    mistral = model == "mistral24b"
    memory_fraction, sequences = {"gemma31b": (0.95, 48), "mistral24b": (0.93, 96),
                                  "qwen27b": (0.94, 96)}.get(model, (0.85, 256))
    llm = LLM(model=path, tokenizer_mode="mistral" if mistral else "auto",
              dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=memory_fraction,
              max_model_len=4096, max_num_seqs=sequences, seed=0, trust_remote_code=True,
              **({"language_model_only":True} if model in ("gemma31b","mistral24b") else {}))
    tok = llm.get_tokenizer() if mistral else AutoTokenizer.from_pretrained(path, local_files_only=True)
    print(json.dumps(spec), file=protocol, flush=True)
    params = SamplingParams(**SAMPLING)
    for line in sys.stdin:
        rows = json.loads(line)
        prompts = []
        for row in rows:
            system, user = row["system_text"], row["prompt_text"]
            if mistral:
                ids = tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":user}],
                                              tokenize=True, add_generation_prompt=True)
            else:
                ids = tok(apply_chat_template(tok, user, system), add_special_tokens=False).input_ids
            if not ids or len(ids) + SAMPLING["max_tokens"] > 4096:
                raise ValueError(f"Invalid input length for {row['prompt_id']}")
            prompts.append(TokensPrompt(prompt_token_ids=ids))
        outputs = llm.generate(prompts, params, use_tqdm=False)
        batch = []
        for row, prompt, out in zip(rows, prompts, outputs, strict=True):
            if list(out.prompt_token_ids) != list(prompt["prompt_token_ids"]) or len(out.outputs) != 1:
                raise ValueError("vLLM result and input mismatch")
            comp = out.outputs[0]
            batch.append(dict(prompt_id=row["prompt_id"], response_text=comp.text,
                              finish_reason=comp.finish_reason, output_tokens=len(comp.token_ids),
                              input_tokens=len(out.prompt_token_ids)))
        print(json.dumps(batch), file=protocol, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
