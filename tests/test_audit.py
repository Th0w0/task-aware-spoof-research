import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from task_aware.audit import snapshot, validate_baseline


class AuditTests(unittest.TestCase):
    def test_baseline_preserves_settings_and_unknowns(self):
        config = json.loads(Path('configs/baseline.json').read_text())
        self.assertIn('xlsr_conversion', validate_baseline(config))
        config['paper_reported']['representative_layers'] = [6, 12, 24]
        with self.assertRaises(ValueError):
            validate_baseline(config)

    def test_gate_cannot_be_silently_enabled(self):
        config = json.loads(Path('configs/baseline.json').read_text())
        config['implementation_ready'] = True
        with self.assertRaises(ValueError):
            validate_baseline(config)

    def test_snapshot_records_hash_and_rejects_dirty_and_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                return subprocess.check_output(['git', '-C', directory, *args], stderr=subprocess.DEVNULL)
            git('init')
            git('config', 'user.email', 'test@example.invalid')
            git('config', 'user.name', 'Test')
            (root / 'model.py').write_text('original\n')
            (root / 'LICENSE').write_text('License to review\n')
            git('add', '.')
            git('commit', '-m', 'fixture')
            result = snapshot(root, ['model.py', 'LICENSE'])
            self.assertEqual(len(result['revision']), 40)
            self.assertEqual(len(result['files_sha256']['model.py']), 64)
            self.assertFalse(result['publication_allowed'])
            self.assertEqual(result['license_files'], ['LICENSE'])
            with self.assertRaises(ValueError):
                snapshot(root, ['../outside'])
            (root / 'model.py').write_text('changed\n')
            with self.assertRaises(ValueError):
                snapshot(root, ['model.py'])
            git('checkout', '--', 'model.py')
            (root / 'untracked').write_text('unreviewed')
            with self.assertRaises(ValueError):
                snapshot(root, ['model.py'])


if __name__ == '__main__':
    unittest.main()
