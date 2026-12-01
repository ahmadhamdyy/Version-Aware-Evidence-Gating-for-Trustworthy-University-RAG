import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.build_official_data import DATA, verify_archive
from scripts.verify_study import differences


ROOT = Path(__file__).resolve().parents[1]


class ReproducibilityTests(unittest.TestCase):
    def run_python(self, *args):
        return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                              env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                              capture_output=True, text=True, check=True)

    def test_archive_tampering_is_detected(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'tamu'
            shutil.copytree(DATA, target)
            with (target / 'archive' / 'fall-2025.ics').open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'snapshots differ'):
                verify_archive(target)

    def test_official_data_rebuild_is_byte_exact(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            self.run_python('scripts/build_official_data.py', '--output', target)
            for name in ('documents.jsonl', 'benchmark.jsonl'):
                with self.subTest(name=name):
                    self.assertEqual((target / name).read_bytes(), (DATA / name).read_bytes())

    def test_repeated_cli_evaluations_match_and_semantic_drift_is_detected(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            reference, candidate = workspace / 'ref', workspace / 'new'
            for target in (reference, candidate):
                self.run_python('-m', 'unirag.cli', 'evaluate', '--output', target,
                                '--systems', 'bm25_standard', 'hybrid_gate', '--seed', 17)
            self.assertEqual(differences(reference, candidate), [])
            target = candidate / 'predictions.jsonl'
            lines = target.read_text().splitlines()
            misleading = json.loads(lines[0])
            misleading['gate_state'] = 'stale'
            lines[0] = json.dumps(misleading)
            target.write_text('\n'.join(lines) + '\n')
            self.assertEqual(differences(reference, candidate), ['predictions.jsonl'])
