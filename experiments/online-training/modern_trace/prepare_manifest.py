"""Pin collector-only synthetic feasibility inputs without modifying modern_pair."""
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here=Path(__file__).resolve().parent
    parent=here.parent/'modern_pair/manifest_v2.json'
    original=json.loads(parent.read_text())
    files=[here/name for name in ('feasibility.py','trace_buffer.py','capture_generator.py','compact_objective.py','test_trace.py','prepare_manifest.py')]
    files.extend(here.parent/'modern_pair'/name for name in ('import_official.py','training_interface.py'))
    files.extend(Path(original['source_path'])/name for name in ('angelslim/compressor/speculative/inference/models/eagle3/eagle3_model.py','angelslim/compressor/speculative/utils/util.py'))
    manifest=dict(source_path=original['source_path'],source_commit=original['source_commit'],models=original['models'],
                  parent_manifest_sha256=sha(parent),local_source_sha256={str(path.resolve()):sha(path) for path in files},
                  prompts=original['prompts'],chat_template=dict(add_generation_prompt=True,enable_thinking=False,add_special_tokens=False),
                  useful_cap=64,max_length=512,tree=original['tree'],gpu_physical_index=6,
                  purpose='Collector and compact objective feasibility ONLY. No optimization/efficacy; original teacher reference diagnostic only.',
                  diagnostics=dict(rtol=2e-4,atol=2e-4,relaxation='none; stop/report on failure'),
                  training_data='Only official prefill/committed verifier tree aux and logits. Temporary full captured logits solely same-data dense objective parity.',
                  commands=dict(test='PYTHONPATH=/tmp/online-eagle-deps OMP_NUM_THREADS=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python -m unittest discover -s experiments/online-training/modern_trace -p test_trace.py -v',
                    run='CUDA_VISIBLE_DEVICES=6 PYTHONPATH=/tmp/online-eagle-deps OMP_NUM_THREADS=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/modern_trace/feasibility.py --manifest experiments/online-training/modern_trace/feasibility_manifest_v1.json --output-dir experiments/online-training/modern_trace/feasibility_v1'))
    output=here/'feasibility_manifest_v1.json'
    with output.open('x') as file:json.dump(manifest,file,indent=2)
    print(output)


if __name__=='__main__':main()
