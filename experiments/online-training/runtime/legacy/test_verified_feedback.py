import argparse,contextlib,io,json
from pathlib import Path
import tempfile
import unittest
from verified_feedback import ROOT,prepare,parameter_fingerprint


class VerifiedFeedbackProtocolTests(unittest.TestCase):
    def test_smoke_and_counterbalanced_full_protocol_are_locked(self):
        prompts=ROOT/'verified_feedback/locked_prompts_s0.json'
        if not prompts.exists():self.skipTest('locked real prompts unavailable')
        data=json.loads(prompts.read_text())
        with tempfile.TemporaryDirectory() as directory:
            manifests=[]
            for smoke in [True,False]:
                path=Path(directory)/('smoke.json' if smoke else 'full.json')
                with contextlib.redirect_stdout(io.StringIO()):prepare(argparse.Namespace(prompts=prompts,smoke=smoke,manifest=path))
                manifests.append(json.loads(path.read_text()))
            smoke,full=manifests
            self.assertEqual(smoke['prompts'],data['prompts'][:4]);self.assertEqual(full['prompts'],data['prompts'])
            self.assertEqual(full['warmup_prompts'],data['warmup_prompts'])
            self.assertEqual([r['seed'] for r in full['replicas']],[0,0])
            self.assertEqual(full['replicas'][0]['arms'],list(reversed(full['replicas'][1]['arms'])))
            self.assertEqual(len(smoke['replicas']),1);self.assertEqual(full['tokens'],64)

    def test_full_parameter_fingerprint_excludes_only_mutable_buffers(self):
        import torch
        model=torch.nn.Linear(3,2);model.register_buffer('kv',torch.zeros(4))
        before,payload=parameter_fingerprint(model)
        self.assertEqual(payload,(3*2+2)*4)
        model.kv.add_(1);self.assertEqual(before,parameter_fingerprint(model)[0])
        with torch.no_grad():model.bias.add_(1)
        self.assertNotEqual(before,parameter_fingerprint(model)[0])


if __name__=='__main__':unittest.main()
