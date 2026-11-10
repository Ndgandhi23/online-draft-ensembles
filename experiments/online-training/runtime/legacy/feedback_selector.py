"""Causal block selection using committed-token/verifier-call feedback only."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Feedback:
    request:int
    prompt_id:str
    useful_tokens:int
    verification_calls:int
    completed:bool=True

    @property
    def score(self):
        if self.useful_tokens<1 or self.verification_calls<1:raise ValueError('positive committed output/calls required')
        return Fraction(self.useful_tokens,self.verification_calls)


class FeedbackSelector:
    def __init__(self,policy):
        if policy not in ['every1','latest','hard']:raise ValueError('unknown policy')
        self.policy=policy;self.pending=[];self.last_request=-1;self.updates=0

    def observe(self,feedback):
        if not feedback.completed or feedback.request!=self.last_request+1:raise ValueError('only chronological completed requests')
        _=feedback.score
        if len(self.pending)>=(1 if self.policy=='every1' else 4):raise ValueError('uncommitted block')
        self.pending.append(feedback);self.last_request=feedback.request
        if len(self.pending)<(1 if self.policy=='every1' else 4):return None
        if self.policy=='hard':return min(self.pending,key=lambda f:(f.score,f.request))
        return self.pending[-1]

    def commit_update(self,selected):
        if selected not in self.pending or len(self.pending)!=(1 if self.policy=='every1' else 4):raise ValueError('invalid update admission')
        self.pending.clear();self.updates+=1


def unique_tensor_storage_bytes(value):
    """Exact logical backing-storage payload; views count once, allocator rounding excluded."""
    seen={}
    def visit(x):
        if hasattr(x,'untyped_storage'):
            storage=x.untyped_storage();key=(str(x.device),storage.data_ptr())
            seen[key]=storage.nbytes()
        elif isinstance(x,dict):
            for v in x.values():visit(v)
        elif isinstance(x,(tuple,list)):
            for v in x:visit(v)
    visit(value)
    return sum(seen.values())

class VerificationCounter:
    """Read-only target-root prehook; init=False is one official tree verification."""
    def __init__(self,model):self.model=model;self.calls=0;self.handle=None
    def __enter__(self):
        def hook(module,args,kwargs):
            if kwargs.get('init',True) is False:self.calls+=1
        self.handle=self.model.register_forward_pre_hook(hook,with_kwargs=True);return self
    def __exit__(self,*exc):self.handle.remove()
