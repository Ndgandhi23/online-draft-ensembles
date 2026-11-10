"""GPU-resident committed verifier capture; no per-cycle host payload copies."""
import torch


class GPUVerifiedTrace:
    def __init__(self, ordered_target_ids, target_support, eos_id, useful_cap=64,
                 retain_full_validation=False):
        if useful_cap<0:raise ValueError('nonnegative cap required')
        if ordered_target_ids.device!=target_support.device:raise ValueError('mapping devices differ')
        self.ids=ordered_target_ids.detach()
        self.support=target_support.detach().bool()
        self.eos_id=int(eos_id);self.cap=useful_cap;self.debug=retain_full_validation
        self.tokens=[];self.aux=[];self.selected=[];self.labels=[];self.members=[];self.full=[]
        self.length=None;self.pending=None;self.finished=False;self.stop_reason=None
        self.cycles=[];self._finalized=None

    @torch.no_grad()
    def prefill(self,tokens,aux,full_logits):
        if self.length is not None or tokens.shape[0]!=1:raise ValueError('fresh single prefill required')
        if aux.shape[:2]!=tokens.shape or full_logits.shape[:2]!=tokens.shape:raise ValueError('prefill alignment mismatch')
        self.P=self.length=tokens.shape[1]
        self.tokens.append(tokens.detach().clone());self.aux.append(aux.detach().clone())
        self.pending=full_logits[0,-1].detach().clone()
        if self.cap==0:self.finished=True;self.stop_reason='cap';self.pending=None

    @torch.no_grad()
    def commit(self,tokens,aux,full_logits,step=None,accepted_extension=None,token_values=None):
        if self._finalized is not None:raise ValueError('cannot append after finalization')
        tokens=tokens.reshape(-1)
        if self.length is None or aux.shape[:2]!=(1,len(tokens)) or len(full_logits)!=len(tokens):raise ValueError('committed path alignment mismatch')
        # Real generator supplies its EXISTING CPU token list. Fallback only for
        # synthetic tests/standalone callers; no auxiliary/logit/probability copy.
        if token_values is None:token_values=tokens.detach().tolist()
        if len(token_values)!=len(tokens):raise ValueError('tiny token metadata length differs')
        keep=0
        if not self.finished:
            remaining=self.cap-(self.length-self.P);values=token_values[:remaining];keep=len(values)
            if self.eos_id in values:keep=values.index(self.eos_id)+1;self.finished=True;self.stop_reason='eos'
            elif keep==remaining:self.finished=True;self.stop_reason='cap'
        if keep:
            rows=torch.cat((self.pending[None],full_logits[:keep-1]),0).detach()
            labels=rows.argmax(-1)
            self.selected.append(rows.index_select(-1,self.ids).float())
            self.labels.append(labels);self.members.append(self.support[labels])
            if self.debug:self.full.append(rows.float().clone())
            self.tokens.append(tokens[:keep][None].detach().clone());self.aux.append(aux[:,:keep].detach().clone())
            self.length+=keep
            self.pending=None if self.finished else full_logits[keep-1].detach().clone()
        self.cycles.append(dict(step=step,accepted_extension=accepted_extension,raw_committed=len(tokens),useful_committed=keep,length=self.length))

    @torch.no_grad()
    def finalize(self):
        if self._finalized is not None:return self._finalized
        if self.length is None:raise ValueError('prefill missing')
        device=self.ids.device;D=len(self.ids)
        tokens=torch.cat(self.tokens,1);aux=torch.cat(self.aux,1)
        selected=torch.cat(self.selected,0) if self.selected else torch.empty(0,D,device=device)
        record=dict(tokens=tokens,aux=aux,target_positions=torch.arange(self.P-1,self.length-1,device=device),
                    probabilities=selected.softmax(-1)[None],
                    full_argmax=torch.cat(self.labels)[None] if self.labels else torch.empty(1,0,dtype=torch.long,device=device),
                    membership=torch.cat(self.members)[None] if self.members else torch.empty(1,0,dtype=torch.bool,device=device),
                    ordered_target_ids=self.ids,prompt_length=self.P,useful_cap=self.cap,
                    stop_reason=self.stop_reason or 'raw_generation_ended',cycles=self.cycles,final_materializations=1,
                    per_cycle_bulk_host_copies=0,inserted_per_cycle_synchronizations=0)
        if self.debug:record['validation_full_logits']=torch.cat(self.full)[None] if self.full else torch.empty(1,0,len(self.support),device=device)
        N=self.length-self.P
        if aux.shape[1]!=self.length or record['probabilities'].shape[1]!=N:raise AssertionError('joint cap alignment failed')
        record['compact_tensor_bytes']=sum(value.numel()*value.element_size() for key,value in record.items() if isinstance(value,torch.Tensor) and key!='validation_full_logits')
        record['temporary_full_logit_bytes']=record.get('validation_full_logits',torch.empty(0)).numel()*4
        self._finalized=record
        self.tokens=[];self.aux=[];self.selected=[];self.labels=[];self.members=[];self.full=[];self.pending=None
        return record
