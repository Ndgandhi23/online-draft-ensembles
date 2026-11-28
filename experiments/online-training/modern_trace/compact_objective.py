"""Validity-guarded official conditional token TTT from compact verified targets."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'modern_pair'))
from training_interface import shift_left,known_response_mask


def move_record(record,device):
    return {key:value.to(device) if isinstance(value,torch.Tensor) and key!='validation_full_logits' else value for key,value in record.items()}


def validate_compact(record,t2d):
    tokens,aux=record['tokens'],record['aux'];B,L=tokens.shape;P=record['prompt_length']
    if B!=1 or aux.shape[:2]!=(B,L):raise ValueError('aligned single-sequence tokens/aux required')
    positions=record['target_positions'];expected=torch.arange(P-1,L-1,device=positions.device)
    if not torch.equal(positions,expected):raise ValueError('missing/padded known response targets')
    probability=record['probabilities'];labels=record['full_argmax'];membership=record['membership']
    if probability.shape[:2]!=(B,len(positions)) or labels.shape!=(B,len(positions)) or membership.shape!=labels.shape:
        raise ValueError('compact target shapes mismatch')
    if not torch.equal(record['ordered_target_ids'].to(t2d.device),t2d.nonzero().flatten()):raise ValueError('ordered reduced-vocabulary columns mismatch')
    if probability.shape[-1]!=int(t2d.sum()):raise ValueError('wrong conditional vocabulary width')
    if labels.numel() and (labels.min()<0 or labels.max()>=len(t2d)):raise ValueError('invalid full-vocabulary argmax')
    if not torch.equal(t2d[labels.to(t2d.device)].bool(),membership.to(t2d.device).bool()):raise ValueError('OOV membership not based on full argmax')
    if not torch.equal(labels.to(tokens.device),tokens[:,positions.to(tokens.device)+1]):raise ValueError('known greedy response label mismatch')
    if not torch.isfinite(probability).all() or (probability<0).any():raise ValueError('invalid conditional probabilities')
    torch.testing.assert_close(probability.sum(-1),torch.ones(B,len(positions),device=probability.device),rtol=1e-5,atol=1e-6)


def compact_token_ttt(model,record,horizon=3):
    validate_compact(record,model.t2d)
    tokens,aux=record['tokens'],record['aux'];B,L=tokens.shape;P=record['prompt_length']
    hidden=model.combine_hidden_states(aux);D=record['probabilities'].shape[-1]
    probability=torch.zeros(B,L,D,device=hidden.device,dtype=torch.float32)
    membership=torch.zeros(B,L,1,device=hidden.device,dtype=torch.bool)
    known=torch.zeros_like(membership)
    selected=record['target_positions'].to(hidden.device)
    probability[:,selected]=record['probabilities'].to(hidden.device).detach()
    membership[:,selected,0]=record['membership'].to(hidden.device)
    known[:,selected,0]=True
    positions=torch.arange(L,device=hidden.device)[None]
    attention=model.prepare_decoder_attention_mask(torch.ones(B,L,dtype=torch.bool,device=hidden.device),(B,L),hidden,0)
    ids=shift_left(tokens);probability=shift_left(probability);membership=shift_left(membership);known=shift_left(known)
    mask=known_response_mask(L,P,device=hidden.device);cache=[[],[]];losses=[];counts=[];known_counts=[]
    for depth in range(horizon):
        if (mask&~known).any():raise ValueError('missing known response probability at active depth')
        hidden,cache=model.encode_layers(model.embed_input_ids(ids),hidden,cache,attention,positions,True)
        logits=model.compute_logits(hidden);active=membership*mask
        loss=-(active*probability*logits.log_softmax(-1)).sum(-1).mean()
        losses.append(loss);counts.append(int(active.sum()));known_counts.append(int(mask.sum()))
        ids=shift_left(ids);probability=shift_left(probability);membership=shift_left(membership);known=shift_left(known);mask=shift_left(mask)
    total=sum((.8**depth)*loss for depth,loss in enumerate(losses))
    if not torch.isfinite(total):raise FloatingPointError('nonfinite compact EAGLE3 token objective')
    return total,dict(losses=[float(x.detach()) for x in losses],active_counts=counts,response_known_counts=known_counts,
                      full_batch_sequence_denominator=B*L,no_feature_regression=True)


def dense_validation_logits(record,target_vocab_size,device):
    """Diagnostic ONLY: same captured full rows, never a full-teacher reference."""
    if 'validation_full_logits' not in record:raise ValueError('temporary captured full rows absent')
    B,L=record['tokens'].shape
    dense=torch.zeros(B,L,target_vocab_size,device=device,dtype=record['validation_full_logits'].dtype)
    dense[:,record['target_positions'].to(device)]=record['validation_full_logits'].to(device)
    return dense
