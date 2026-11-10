"""Freeze the approved engineering-only GPU collector cost trial."""
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here=Path(__file__).resolve().parent;parent=here.parent
    base=json.loads((parent/'feasibility_manifest_v1.json').read_text())
    files=[here/name for name in ('gpu_trace.py','instrument.py','trial.py','test_gpu_trace.py','prepare_manifest.py','DESIGN.md')]
    files.extend(parent/name for name in ('trace_buffer.py','capture_generator.py','compact_objective.py','numerical_audit.py','feasibility.py'))
    files.extend(parent.parent/'modern_pair'/name for name in ('training_interface.py','import_official.py'))
    files.extend(Path(base['source_path'])/name for name in ('angelslim/compressor/speculative/inference/models/eagle3/eagle3_model.py','angelslim/compressor/speculative/utils/util.py'))
    manifest=dict(source_path=base['source_path'],source_commit=base['source_commit'],models=base['models'],tree=base['tree'],prompts=base['prompts'],
        chat_template=dict(add_generation_prompt=True,enable_thinking=False,add_special_tokens=False),useful_cap=64,max_length=512,gpu_physical_index=6,
        local_source_sha256={str(path.resolve()):sha(path) for path in files},
        original_failed_v1_result_sha256=sha(parent/'feasibility_v1/results.json'),numerical_audit_sha256=sha(parent/'numerical_audit_v1/results.json'),
        revised_gate=dict(raw_hooks_tokens_labels_membership='exact',same_capture_loss_all_gradients='bitwise',per_layer_relative_l2_lt=1e-5,
                          max_per_token_relative_l2_lt=1e-4,teacher_logits_rtol=2e-4,teacher_logits_atol=2e-4,
                          loss_relative_lt=1e-4,nonzero_parameter_gradient_relative_lt=1e-4,zero_reference_gradient_absolute_lt=1e-6,
                          approval='Explicit parent review after separate read-only audit, before any learning. Original failed artifact unchanged.'),
        parameter_modes=dict(lora='restricted rank8 fc/q/k/v/o/gate/up/down, other draft frozen',full='all official draft params except embed_tokens;136847360'),
        warmup_orders=['ABC','CBA'],measured_orders=['ABC','CBA','BCA','ACB','CAB','BAC','ABC','CBA'],repeats_per_method_per_probe=8,
        methods=dict(A='original serve + extra full teacher + compact GPU payload preparation',B='immutable CPU prototype no debug full retention + finalization + H2D',C='GPU resident capture + final GPU materialization, no debug full retention'),
        optimizer_steps=0,efficacy=False,command='CUDA_VISIBLE_DEVICES=6 PYTHONPATH=/tmp/online-eagle-deps OMP_NUM_THREADS=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/modern_trace/gpu_resident/trial.py --manifest experiments/online-training/modern_trace/gpu_resident/manifest_v1.json --output-dir experiments/online-training/modern_trace/gpu_resident/trial_v1')
    output=here/'manifest_v1.json'
    with output.open('x') as out:json.dump(manifest,out,indent=2)
    print(output)


if __name__=='__main__':main()
