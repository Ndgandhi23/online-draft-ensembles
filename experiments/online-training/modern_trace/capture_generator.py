"""Isolated minimal copy of pinned official generation; upstream stays untouched."""
import difflib
import hashlib
import inspect
import textwrap
from pathlib import Path


def instrument_official(server, collector, artifact_dir):
    method=inspect.unwrap(type(server).eagle_generate)
    original=textwrap.dedent(inspect.getsource(method))
    captured=original
    old='draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, _, _ = ('
    new='draft_tokens, retrieve_indices, tree_mask, tree_position_ids, logits, captured_prefill_aux, _ = ('
    if captured.count(old)!=1:
        raise ValueError('pinned official prefill signature changed')
    captured=captured.replace(old,new)
    old='    accept_length_list = []'
    if captured.count(old)!=1:
        raise ValueError('pinned official prefill insertion point changed')
    captured=captured.replace(old,'    _verified_collector.prefill(input_ids, captured_prefill_aux, logits)\n\n'+old)
    old='        # Update inference inputs'
    if captured.count(old)!=1:
        raise ValueError('pinned official committed-path insertion point changed')
    insertion='''        _verified_collector.commit(
            candidates[best_candidate, : int(accept_length) + 1],
            hidden_state_new[:, retrieve_indices[best_candidate, : int(accept_length) + 1]],
            logits[best_candidate, : int(accept_length) + 1],
            step=int(step), accepted_extension=int(accept_length),
        )

'''
    captured=captured.replace(old,insertion+old)
    artifact_dir=Path(artifact_dir);artifact_dir.mkdir(parents=True,exist_ok=True)
    for name,body in [('official_eagle_generate.py',original),('captured_eagle_generate.py',captured),('capture_only.diff',''.join(difflib.unified_diff(original.splitlines(True),captured.splitlines(True),fromfile='official',tofile='isolated_capture')))]:
        path=artifact_dir/name
        if path.exists() and path.read_text()!=body:
            raise ValueError('existing generator artifact differs')
        if not path.exists():path.write_text(body)
    namespace=dict(method.__globals__)
    namespace['_verified_collector']=collector
    exec(compile(captured,str(artifact_dir/'captured_eagle_generate.py'),'exec'),namespace)
    function=namespace[method.__name__].__get__(server,type(server))
    return function,dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),captured_sha256=hashlib.sha256(captured.encode()).hexdigest(),upstream_modified=False)
