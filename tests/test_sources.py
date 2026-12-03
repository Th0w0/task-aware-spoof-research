import json
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from task_aware.sources import lock_sources, verify_lock, write_lock


class SourceLockTests(unittest.TestCase):
    def test_real_checkout_pinning_and_wrong_origin_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / 'project'
            project.mkdir()
            source_root = root / 'upstream'
            checkout = source_root / 'fixture'
            checkout.mkdir(parents=True)
            def git(*args):
                return subprocess.check_output(['git', '-C', str(checkout), *args], stderr=subprocess.DEVNULL)
            git('init')
            git('config', 'user.name', 'Test')
            git('config', 'user.email', 'test@example.invalid')
            git('remote', 'add', 'origin', 'https://example.invalid/fixture.git')
            (checkout / 'model.py').write_text('original\n')
            (checkout / 'LICENSE').write_text('License fixture\n')
            git('add', '.')
            git('commit', '-m', 'fixture')
            specs = {'fixture': {'url': 'https://example.invalid/fixture.git', 'files': ['model.py', 'LICENSE']}}
            with patch('task_aware.sources.SOURCES', specs):
                record = lock_sources(source_root, project)
                self.assertEqual(record['sources'][0]['revision'], git('rev-parse', 'HEAD').decode().strip())
                self.assertFalse(record['implementation_ready'])
                verify_lock(record, record)
                for field, value in [('revision', '0' * 40), ('files_sha256', {}),
                                     ('url', 'https://example.invalid/wrong.git'),
                                     ('license_files', [])]:
                    changed = deepcopy(record)
                    changed['sources'][0][field] = value
                    with self.assertRaisesRegex(ValueError, field):
                        verify_lock(changed, record)
                changed = deepcopy(record)
                changed['sources'].append(changed['sources'][0])
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    verify_lock(changed, record)
                output = root / 'sources.lock.json'
                write_lock(output, record)
                self.assertEqual(json.loads(output.read_text()), record)
                git('remote', 'set-url', 'origin', 'https://example.invalid/wrong.git')
                with self.assertRaisesRegex(ValueError, 'origin'):
                    lock_sources(source_root, project)
                self.assertEqual(json.loads(output.read_text()), record)

    def test_prevents_vendoring_or_implicit_network_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'outside'):
                lock_sources(root / 'vendor', root)
            with self.assertRaisesRegex(ValueError, 'Missing checkout'):
                lock_sources(root / 'missing', root / 'project')
