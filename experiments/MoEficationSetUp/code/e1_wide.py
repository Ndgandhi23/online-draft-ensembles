"""E1: 2x-wide dense FFN, function-preserving init from the public head FFN; trained exactly like B1."""
import importlib, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe
from moe import MoEFFN, rms, evaluate
run = importlib.import_module("02_run")


class WideFFN(nn.Module):
    def __init__(self, norm_w, gate, up, down):
        super().__init__()
        self.register_buffer("norm_w", norm_w.float().clone())
        self.gate = nn.Parameter(torch.cat([gate, gate]).float().clone())
        self.up = nn.Parameter(torch.cat([up, up]).float().clone())
        self.down = nn.Parameter(0.5 * torch.cat([down, down], 1).float().clone())

    def forward(self, x, mode="all", K=1):
        n = rms(x, self.norm_w)
        a = F.silu(F.linear(n, self.gate)) * F.linear(n, self.up)
        return (x + F.linear(a, self.down))[:, None], {}


def main():
    torch.manual_seed(0); np.random.seed(0)
    lm_head = torch.load(os.path.join(run.CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)
    tr, va = run.split_val(run.load_split("train"))
    evals = {"gsm_test": run.load_split("gsm_test"), "spider": run.load_split("spider")}
    nw, gate, up, down = run.head_ffn_weights()
    model = WideFFN(nw, gate, up, down).cuda()
    dense = MoEFFN(nw, gate, up, down).cuda()
    x = tr["ffn_in"][:512].cuda().float()
    notes = {}
    with torch.no_grad():
        notes["init_maxabs_diff_fp32"] = (model(x)[0] - dense(x, "all")[0]).abs().max().item()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            notes["init_maxabs_diff_bf16_autocast"] = (model(x)[0].float() - dense(x, "all")[0].float()).abs().max().item()
        notes["output_absmax"] = dense(x, "all")[0].abs().max().item()
        I = gate.shape[0]; g = torch.Generator(device="cuda").manual_seed(123)
        for P in (model.gate, model.up):
            std = P[:I].std(1, keepdim=True)
            P[I:] += 1e-3 * std * torch.randn(P[I:].shape, device="cuda", generator=g)
        notes["post_noise_maxabs_diff_fp32"] = (model(x)[0] - dense(x, "all")[0]).abs().max().item()
    print(notes, flush=True)
    log = []
    run.train(model, tr, va, lm_head, "all", 1, 6, 5e-5, 512, seed=0, log=log)
    torch.save(model.state_dict(), os.path.join(run.CACHE, "ckpt", "B1w2_s0.pt"))
    results = {}
    for dn, d in evals.items():
        r, hits = evaluate(model, d, lm_head, "all", 1)
        results[f"final/dense/{dn}"] = r
        np.savez(os.path.join(run.RES, f"B1w2_s0_final_dense_{dn}.npz"), pid=d["pid"].numpy(), **hits)
        print(dn, r["single"], flush=True)
    args = dict(run="B1w2", seed=0, epochs=6, lr=5e-5, bs=512, beta=None, K=3, n_train=None, tag="")
    json.dump(dict(args=args, beta=None, notes=notes, log=log, results=results),
              open(os.path.join(run.RES, "B1w2_s0.json"), "w"), indent=1)
    b1 = json.load(open(os.path.join(run.RES, "B1_s0.json")))
    v = lambda j: [l for l in j["log"] if "epoch" in l][-1]["val"]["single"]
    print("val top1 B1w2", v(dict(log=log))["1" if False else 1], "B1", v(b1)["1"])
    for dn in evals:
        print(dn, "B1", {k: round(x, 4) for k, x in b1["results"][f"final/dense/{dn}"]["single"].items()})


main()
