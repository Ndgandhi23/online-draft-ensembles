"""Explicit e3.Head -> official EAGLE1 v1 mapping, including optional LoRA merge."""
import argparse
import json
from pathlib import Path
import sys
import torch

LINEARS = dict(fc='fc', q='layers.0.self_attn.q_proj', k='layers.0.self_attn.k_proj',
               v='layers.0.self_attn.v_proj', o='layers.0.self_attn.o_proj',
               gate='layers.0.mlp.gate_proj', up='layers.0.mlp.up_proj', down='layers.0.mlp.down_proj')


def export_state(public, checkpoint, lora=None, scale=1.0):
    """Return upstream keys. Public supplies frozen embedding; require full trunk.

    LoRA state uses n.A/n.B as saved by LoraHead.get_state. Alpha/r is caller's
    explicit scale (existing studies use 1). Reject unknown or missing tensors.
    """
    expected = {n+'.weight' for n in LINEARS} | {'fc.bias', 'norm_w'}
    if set(checkpoint) - (expected | {'embed'}):
        raise ValueError('unknown checkpoint tensors')
    if expected - set(checkpoint):
        raise ValueError('incomplete cached head checkpoint')
    if lora is not None and set(lora) != {n+'.'+ab for n in LINEARS for ab in 'AB'}:
        raise ValueError('incomplete or unknown LoRA tensors')
    out = dict(public)
    for n, dest in LINEARS.items():
        w = checkpoint[n+'.weight']
        if lora is not None:
            A, B = lora[n+'.A'], lora[n+'.B']
            if B.shape[0] != w.shape[0] or A.shape[1] != w.shape[1] or B.shape[1] != A.shape[0]:
                raise ValueError('LoRA shape mismatch: '+n)
            w = w.float() + scale * (B.float() @ A.float())
        if out[dest+'.weight'].shape != w.shape:
            raise ValueError('trunk shape mismatch: '+n)
        out[dest+'.weight'] = w
    for dest, src in [('fc.bias','fc.bias'),('layers.0.post_attention_layernorm.weight','norm_w')]:
        if out[dest].shape != checkpoint[src].shape:
            raise ValueError('shape mismatch: '+dest)
        out[dest] = checkpoint[src]
    if 'embed' in checkpoint and not torch.equal(checkpoint['embed'], public['embed_tokens.weight'].to(checkpoint['embed'].dtype)):
        raise ValueError('embedding differs from public head')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upstream', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--lora-state', type=Path)
    a = ap.parse_args()
    if a.output.exists(): raise ValueError('fresh output required')
    code = Path(__file__).resolve().parents[1]/'MoEficationSetUp/code'
    sys.path[:0] = [str(a.upstream),str(code)]
    import e3_views as e3
    from eagle.model.cnets import Model
    from eagle.model.configs import EConfig
    public=e3.load_sd()
    checkpoint=torch.load(Path(e3.CACHE)/'ckpt/e9_T1_12k.pt',map_location='cpu',weights_only=True)
    lora=torch.load(a.lora_state,map_location='cpu',weights_only=True)['lora'] if a.lora_state else None
    mapped=export_state(public,checkpoint,lora)
    upstream=Model(EConfig.from_pretrained(Path(e3.CACHE)/'eagle_head/config.json'),bias=True)
    upstream.load_state_dict(mapped,strict=True)
    upstream=upstream.cuda().float().eval()
    cached=e3.Head(public,1).cuda().float().eval()
    cached.load_state_dict(checkpoint,strict=False)
    if lora:
        for n in LINEARS:
            getattr(cached,n).weight.data.copy_(mapped[LINEARS[n]+'.weight'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(29)
    cases=[]
    with torch.inference_mode():
        for length in [1,7,31]:
            ids=torch.randint(0,32000,(1,length),device='cuda')
            feats=torch.randn(1,length,4096,device='cuda')
            ref=cached(ids,[feats])
            got=upstream(feats,ids,use_cache=False)
            err=(ref-got).abs()
            torch.testing.assert_close(ref,got,rtol=2e-4,atol=2e-4)
            cases.append(dict(length=length,max_abs=float(err.max()),mean_abs=float(err.mean())))
        bt=e3.make_batch([('sharegpt_train',19)],['final'],{'final':1.0})
        feats=bt['feats']['final']; ids=bt['nxt']
        ref=cached(ids,[feats]);got=upstream(feats,ids,use_cache=False)
        torch.testing.assert_close(ref,got,rtol=2e-4,atol=2e-4)
        cases.append(dict(cache_item=['sharegpt_train',19],length=ids.shape[1],max_abs=float((ref-got).abs().max())))
    a.output.write_text(json.dumps(dict(passed=True,lora_state=str(a.lora_state),cases=cases,
        tolerance=dict(rtol=2e-4,atol=2e-4),dtype='float32',note='Head feature parity, not fp16 token identity or target quantization parity.'),indent=2))


if __name__=='__main__': main()
