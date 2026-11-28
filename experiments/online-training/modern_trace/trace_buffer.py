"""Capture committed official EAGLE3 verifier states without target forwards."""
import time
import torch


class VerifiedTrace:
    def __init__(self, ordered_target_ids, target_vocab_size, eos_id, useful_cap=64,
                 retain_full_validation=False):
        if useful_cap < 0:
            raise ValueError('nonnegative useful cap required')
        self.target_ids = ordered_target_ids.detach().long().cpu().clone()
        if not torch.equal(self.target_ids, self.target_ids.sort().values) or self.target_ids.unique().numel()!=len(self.target_ids):
            raise ValueError('draft columns must be unique ascending target IDs')
        self.support = torch.zeros(target_vocab_size, dtype=torch.bool)
        self.support[self.target_ids] = True
        self.eos_id, self.cap = int(eos_id), useful_cap
        self.retain_full_validation = retain_full_validation
        self.capture_seconds = 0.
        self.synchronization_wait_seconds = 0.
        self.cycles = []
        self.tokens, self.aux = [], []
        self.positions, self.probabilities, self.argmax, self.membership = [], [], [], []
        self.full_validation = []
        self.pending = None
        self.length = None
        self.finished = False
        self.stop_reason = None
        self._device_ids = {}

    def _start(self, tensor):
        before=time.perf_counter()
        if tensor.is_cuda:
            torch.cuda.synchronize(tensor.device)
        self.synchronization_wait_seconds += time.perf_counter()-before
        return time.perf_counter()

    @torch.no_grad()
    def prefill(self, tokens, aux, full_logits):
        start=self._start(full_logits)
        if self.length is not None or tokens.ndim!=2 or tokens.shape[0]!=1:
            raise ValueError('one fresh single-sequence prefill required')
        if aux.shape[:2]!=tokens.shape or full_logits.shape[:2]!=tokens.shape:
            raise ValueError('prefill token/state/logit alignment mismatch')
        self.P=self.length=tokens.shape[1]
        self.tokens.append(tokens.detach().cpu().clone())
        self.aux.append(aux.detach().cpu().clone())
        self.pending=full_logits[0,-1].detach().clone()
        if self.cap==0:
            self.finished=True;self.stop_reason='cap';self.pending=None
        self.capture_seconds += time.perf_counter()-start

    @torch.no_grad()
    def commit(self, tokens, aux, full_logits, step=None, accepted_extension=None):
        start=self._start(full_logits)
        tokens=tokens.reshape(-1)
        if self.length is None or aux.shape[:2]!=(1,len(tokens)) or full_logits.ndim!=2 or len(full_logits)!=len(tokens):
            raise ValueError('committed token/state/logit alignment mismatch')
        raw=len(tokens);keep=0
        if not self.finished:
            remaining=self.cap-(self.length-self.P)
            values=tokens[:remaining].detach().cpu().tolist()
            keep=len(values)
            if self.eos_id in values:
                keep=values.index(self.eos_id)+1
                self.finished=True;self.stop_reason='eos'
            elif keep==remaining:
                self.finished=True;self.stop_reason='cap'
        if keep:
            # Previous final state predicts this cycle's root. Current final
            # state has an unknown next label until the following cycle.
            rows=torch.cat((self.pending[None],full_logits[:keep-1]),dim=0).detach()
            labels=rows.argmax(-1).cpu()
            committed=tokens[:keep].detach().cpu()
            if not torch.equal(labels,committed):
                raise AssertionError('captured verifier argmax does not label committed greedy path')
            device=str(rows.device)
            if device not in self._device_ids:
                self._device_ids[device]=self.target_ids.to(rows.device)
            selected=rows.index_select(-1,self._device_ids[device]).float()
            prob=selected.softmax(-1)
            self.positions.append(torch.arange(self.length-1,self.length+keep-1))
            self.probabilities.append(prob.cpu().clone())
            self.argmax.append(labels.clone())
            self.membership.append(self.support[labels].clone())
            if self.retain_full_validation:
                self.full_validation.append(rows.float().cpu().clone())
            self.tokens.append(committed[None].clone())
            self.aux.append(aux[:,:keep].detach().cpu().clone())
            self.length+=keep
            self.pending=None if self.finished else full_logits[keep-1].detach().clone()
        self.cycles.append(dict(step=step,accepted_extension=accepted_extension,
                                raw_committed=raw,useful_committed=keep,length=self.length))
        self.capture_seconds += time.perf_counter()-start

    def finalize(self):
        if self.length is None:
            raise ValueError('no prefill captured')
        D=len(self.target_ids)
        record=dict(tokens=torch.cat(self.tokens,1),aux=torch.cat(self.aux,1),
                    target_positions=torch.cat(self.positions) if self.positions else torch.empty(0,dtype=torch.long),
                    probabilities=torch.cat(self.probabilities,0)[None] if self.probabilities else torch.empty(1,0,D),
                    full_argmax=torch.cat(self.argmax)[None] if self.argmax else torch.empty(1,0,dtype=torch.long),
                    membership=torch.cat(self.membership)[None] if self.membership else torch.empty(1,0,dtype=torch.bool),
                    ordered_target_ids=self.target_ids.clone(),prompt_length=self.P,
                    useful_cap=self.cap,stop_reason=self.stop_reason or 'raw_generation_ended',cycles=self.cycles,
                    capture_seconds=self.capture_seconds,synchronization_wait_seconds=self.synchronization_wait_seconds)
        N=record['tokens'].shape[1]-self.P
        if record['aux'].shape[1]!=self.P+N or len(record['target_positions'])!=N:
            raise AssertionError('joint token/state/known-target cap failed')
        if not torch.equal(record['target_positions'],torch.arange(self.P-1,self.P+N-1)):
            raise AssertionError('missing known response targets')
        if self.retain_full_validation:
            record['validation_full_logits']=torch.cat(self.full_validation)[None] if self.full_validation else torch.empty(1,0,len(self.support))
        record['compact_tensor_bytes']=sum(value.numel()*value.element_size() for key,value in record.items() if isinstance(value,torch.Tensor) and key!='validation_full_logits')
        record['temporary_full_logit_bytes']=record.get('validation_full_logits',torch.empty(0)).numel()*4
        return record
