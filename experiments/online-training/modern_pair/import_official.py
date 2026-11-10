"""Load official inference implementation without optional benchmark/train imports.

Only the speculative package __init__ is bypassed; inference modules are unchanged.
The official package __init__ eagerly imports benchmark dependencies unused here.
"""
import sys,types
from pathlib import Path


def load_eagle3(source):
    source=Path(source)
    sys.path.insert(0,str(source))
    name='angelslim.compressor.speculative'
    module=types.ModuleType(name);module.__path__=[str(source/'angelslim/compressor/speculative')]
    module.__package__=name
    sys.modules[name]=module
    from angelslim.compressor.speculative.inference.models.eagle3.eagle3_model import Eagle3Model
    return Eagle3Model
