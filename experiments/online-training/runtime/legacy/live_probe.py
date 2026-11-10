"""Offline-cache target-only greedy timing feasibility probe; not an SD benchmark."""
import argparse
import json
import os
from pathlib import Path
import time
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--max-new-tokens', type=int, default=32)
    ap.add_argument('--upstream', type=Path)
    a = ap.parse_args()
    if a.output.exists() or not 1 <= a.max_new_tokens <= 64:
        raise ValueError('fresh output and bounded token count required')
    root = Path(__file__).resolve().parents[1] / 'MoEficationSetUp/cache/vicuna'
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(root, use_fast=False, local_files_only=True)
    if a.upstream:
        import sys
        sys.path.insert(0, str(a.upstream))
        from eagle.model.ea_model import EaModel
        model = EaModel.from_pretrained(base_model_path=str(root),
            ea_model_path=str(root.parent/'eagle_head'), torch_dtype=torch.float16,
            local_files_only=True).cuda().eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(root, torch_dtype=torch.float16,
                  local_files_only=True, attn_implementation='eager').cuda().eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    prompts = ['USER: Compute 17 + 28. Explain briefly. ASSISTANT:',
               'USER: Write a Python function that returns the square of an integer. ASSISTANT:']
    rows = []
    with torch.inference_mode():
        for prompt in prompts:
            inputs = tok(prompt, return_tensors='pt').to('cuda')
            runs = []
            for repeat, mode in enumerate(['naive', 'speculative', 'speculative', 'naive'] if a.upstream else ['target', 'target']):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == 'naive':
                    for output in model.naive_generate(inputs.input_ids, max_steps=a.max_new_tokens):
                        pass
                elif mode == 'speculative':
                    output = model.eagenerate(inputs.input_ids, max_new_tokens=a.max_new_tokens-1)
                else:
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens,
                                            pad_token_id=tok.eos_token_id, use_cache=True)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                generated = output[0, inputs.input_ids.shape[1]:].tolist()
                actual_tokens = len(generated)
                generated = generated[:a.max_new_tokens]
                if tok.eos_token_id in generated:
                    generated = generated[:generated.index(tok.eos_token_id)+1]
                runs.append(dict(repeat=repeat, mode=mode, seconds=elapsed, tokens=len(generated),
                                 actual_generated_tokens=actual_tokens, token_ids=generated))
            rows.append(dict(prompt=prompt, input_tokens=inputs.input_ids.numel(), repeats=runs,
                             deterministic_equivalence=all(r['token_ids'] == runs[0]['token_ids'] for r in runs)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(kind='official EAGLE1 frozen live feasibility' if a.upstream else 'target-only feasibility',
        target=str(root.resolve()), target_dtype='float16', attention='eager', gpu=torch.cuda.get_device_name(),
        max_new_tokens=a.max_new_tokens, load_seconds=load_seconds, rows=rows,
        caveats=['Synthetic development prompts only; no sealed pool.',
                 'No quantization: different target numerical path from cached NF4 experiments.',
                 'Synthetic short feasibility sample; no method speedup or general performance claim.',
                 'Speculative outputs may overshoot token cap; counted useful prefix is capped, runtime includes overshoot.',
                 'Official naive path performs a final unused target forward; comparison not optimized serving.',
                 'Synchronized timings exclude model/tokenizer load and tokenization.']), indent=2))


if __name__ == '__main__':
    main()
