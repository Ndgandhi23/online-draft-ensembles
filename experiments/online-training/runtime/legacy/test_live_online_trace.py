import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from live_online_trace import prepare,ROOT


class TraceIntegrationProtocolTests(unittest.TestCase):
    def test_smoke_keeps_reserved_prefix_and_stops_at_two_requests(self):
        parent=ROOT/'live_online_32_manifest_v2.json'
        if not parent.exists():self.skipTest('frozen32request protocol unavailable')
        base=json.loads(parent.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            with contextlib.redirect_stdout(io.StringIO()):prepare(argparse.Namespace(base_manifest=parent,smoke=True,manifest=path))
            m=json.loads(path.read_text())
            self.assertEqual(m['prompts'],base['prompts'][:2])
            self.assertEqual(m['tokens'],64)
            self.assertEqual(set(m['arms']),{'frozen','head_extra_teacher','head_verified_trace'})
            self.assertEqual(m['boundary_checkpoints'],[2])
            self.assertEqual(m['parity_requests'],[0,1])
            self.assertIn('trace_eagle.py',m['source_sha256'])
            with self.assertRaises(FileExistsError):
                with contextlib.redirect_stdout(io.StringIO()):prepare(argparse.Namespace(base_manifest=parent,smoke=True,manifest=path))

class FullTraceProtocolTests(unittest.TestCase):
    def test_full_run_reverses_smoke_order_without_changing_reserved_prompts(self):
        from live_online_trace_v2 import prepare as prepare_v2
        parent=ROOT/'live_online_32_manifest_v2.json'
        if not parent.exists():self.skipTest('frozen32request protocol unavailable')
        base=json.loads(parent.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            with contextlib.redirect_stdout(io.StringIO()):prepare_v2(argparse.Namespace(base_manifest=parent,smoke=False,manifest=path))
            m=json.loads(path.read_text())
            self.assertEqual(m['prompts'],base['prompts'])
            self.assertEqual(m['arms'],['head_extra_teacher','frozen','head_verified_trace'])
            self.assertEqual(m['boundary_checkpoints'],[8,24,32])
            self.assertEqual(m['parity_requests'],[0,31])


if __name__=='__main__':unittest.main()
