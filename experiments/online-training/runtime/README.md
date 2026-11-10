# Historical shared runtime

`legacy/` contains the byte-preserved Python implementations, analyzers and tests from the original flat online-training directory. Keeping their sibling imports together avoids changing experimental algorithms or hash-locked source files. `MoEficationSetUp` and internal artifact links supply the original parent/sibling layout without adding aliases to the online-training root.

The repository-relative [path map](../PATH_MAP.json) records every moved file, its original path, current location, byte count and SHA256. README hashes describe the pre-migration navigation text; other mapped source, manifest, checkpoint and result bytes must match exactly. Frozen manifests are never rewritten in place.

## Reproduction

From the repository root, validate all archived bytes:

```bash
python3 experiments/online-training/runtime/reproduce.py --verify-only
```

Run a safe archived CPU command in a recreated historical working directory:

```bash
python3 experiments/online-training/runtime/reproduce.py test_budget.py
```

For a frozen manifest containing absolute checkout paths, validate its recorded source/checkpoint hashes and create an explicitly labelled temporary copy containing only path substitutions:

```bash
python3 experiments/online-training/runtime/reproduce.py \
  --view /tmp/online-history-view \
  --manifest experiments/online-training/live_transfer_manifest.json
```

The command prints the recreated layout root and `PATH_REMAPPED_MANIFEST.json` location. The accompanying provenance JSON records both manifest hashes and the limited transformation. Recorded hash values remain unchanged. Pass that temporary manifest explicitly when reproducing a historical runner. If a historical hash disagrees with available archived bytes, the helper stops and reports the missing or changed snapshot; a reconstructed layout cannot recover a source version absent before this cleanup.

Existing relative `experiments/...` commands resolve inside the view. Absolute `.../experiments/...` strings in a supplied manifest are remapped into the view, including dictionary keys. External model/upstream `/tmp` paths remain unchanged and must be provisioned separately at their pinned revisions. Absolute paths embedded directly in source are not rewritten; such scripts require their recorded external inputs or an explicit command-line override. Model caches and external dependencies are not bundled.

Use the same Python environment/dependency pins recorded by each study. GPU runs require fresh output locations, the study's recorded device configuration and explicit selection of the appropriate manifest; no GPU job is launched by preparing a view. Links into existing artifact directories expose archived data, so choose fresh outputs when running experiments.

A full CPU unit suite can run against the archived runtime using the CUDA-capable Python environment with GPUs hidden:

```bash
python3 experiments/online-training/runtime/reproduce.py --view /tmp/online-history-tests
cd /tmp/online-history-tests
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python \
  -m unittest discover \
  -s experiments/online-training/runtime/legacy -p 'test_*.py' -v
```

If using the recreated view, select the actual archived runtime directory when running discovery (the view preserves old flat script names). Alternatively run discovery directly from the repository root when tests do not read old artifact paths.
