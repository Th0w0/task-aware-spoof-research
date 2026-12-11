"""Calibration input/report contracts, without ML imports or audio reads."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from task_aware.calibration import probe_config, _arguments, _publish, main


class CalibrationTests(unittest.TestCase):
    def test_probe_keeps_epsilon_required_but_not_coefficient_or_optimizer(self):
        config = json.loads(Path('configs/distill_joint.template.json').read_text())
        before = deepcopy(config)
        prepared, pending = probe_config(config)
        self.assertEqual(config, before)
        self.assertIn('prior.epsilon', pending)
        self.assertNotIn('prior.coefficient', pending)
        self.assertFalse(any(path.startswith(('optimization.', 'trainer.', 'data.validation['))
                             for path in pending))
        self.assertEqual(prepared['prior']['coefficient'], 0.)

    def test_further_and_resume_are_rejected(self):
        further = json.loads(Path('configs/distill_further.template.json').read_text())
        with self.assertRaisesRegex(ValueError, 'fresh joint'):
            probe_config(further)
        joint = json.loads(Path('configs/distill_joint.template.json').read_text())
        joint['resume_checkpoint'] = 'previous.ckpt'
        with self.assertRaisesRegex(ValueError, 'fresh joint'):
            probe_config(joint)

    def test_missing_or_invalid_ratio_cannot_choose_a_weight(self):
        for ratio in (None, True, 0., -1., float('inf'), float('nan')):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                _arguments(batches=2, ratio=ratio)
        for batches in (True, 0, -1, 2.):
            with self.subTest(batches=batches), self.assertRaises(ValueError):
                _arguments(batches=batches, ratio=1.)

    def test_nonfinite_report_cannot_overwrite_existing_result(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result.json'
            output.write_text('existing result\n')
            with self.assertRaises(ValueError):
                _publish(output, {'coefficient': float('nan')})
            self.assertEqual(output.read_text(), 'existing result\n')
            self.assertEqual(list(Path(directory).iterdir()), [output])
            _publish(output, {'coefficient': .25})
            self.assertEqual(json.loads(output.read_text())['coefficient'], .25)

    def test_cli_report_cannot_replace_its_source_config(self):
        source = Path('configs/distill_joint.template.json').read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'joint.json'
            config.write_bytes(source)
            argv = ['calibrate', 'run', str(config), '--batches', '2', '--ratio', '1',
                    '--device', 'cpu', '--output', str(config)]
            with patch('sys.argv', argv), redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as stopped:
                    main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn('overwrite the joint config', error.getvalue())
            self.assertEqual(config.read_bytes(), source)


if __name__ == '__main__':
    unittest.main()
