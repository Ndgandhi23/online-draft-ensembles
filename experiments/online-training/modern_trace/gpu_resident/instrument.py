"""Isolated GPU collector copy reuses official already-host-visible token metadata."""
import difflib
import inspect
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from capture_generator import instrument_official


def prepare_gpu_generator(server,collector,path,audit_hooks=False):
    path=Path(path)
    _,metadata=instrument_official(server,collector,path/'base_copy')
    original=(path/'base_copy/captured_eagle_generate.py').read_text()
    old='            step=int(step), accepted_extension=int(accept_length),'
    new=old+'\n            token_values=new_token_ids[: int(accept_length) + 1],'
    if audit_hooks:
        new += '\n            raw_indices=retrieve_indices[best_candidate, : int(accept_length) + 1],'
    if original.count(old)!=1:raise ValueError('pinned capture insertion changed')
    copied=original.replace(old,new)
    # The official loop already copied accepted length into this CPU list.
    # Reuse it only inside our callback block; do not add scalar CUDA reads
    # between newly queued capture gathers, and leave original code unchanged.
    start=copied.index('        _verified_collector.commit(')
    end=copied.index('        # Update inference inputs',start)
    copied=copied[:start]+copied[start:end].replace('int(accept_length)','accept_length_list[-1]')+copied[end:]
    output=path/'gpu_eagle_generate.py'
    if output.exists() and output.read_text()!=copied:raise ValueError('existing GPU generator differs')
    if not output.exists():output.write_text(copied)
    diff=path/'gpu_metadata_only.diff'
    if not diff.exists():diff.write_text(''.join(difflib.unified_diff(original.splitlines(True),copied.splitlines(True),fromfile='CPU_capture',tofile='GPU_capture_existing_metadata')))
    namespace=dict(inspect.unwrap(type(server).eagle_generate).__globals__);namespace['_verified_collector']=collector
    exec(compile(copied,str(output),'exec'),namespace)
    return namespace['eagle_generate'].__get__(server,type(server)),metadata


def set_collector(copied,collector):
    inspect.unwrap(copied).__globals__['_verified_collector']=collector
