"""Ambiguous, recursive and overly deep configurations fail closed."""
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from src.handlers.error_handler import ConfigError
from src.llm.utils import load_yaml

class ConfigurationQuality(unittest.TestCase):
    def test_ambiguous_and_complex_yaml_rejected(self):
        cases = (
            ('x: 1\nx: 2\n', 'Duplicate'),
            ('settings:\n  model: good\n  model: confidential-do-not-log\n', 'Duplicate'),
            ('field: &a {again: *a}\n', 'aliases'),
            ('field: {<<: {other: 1}}\n', 'merge'),
            ('123: value\n', 'keys must be strings'),
            ('field: ' + '[' * 30 + '0' + ']' * 30, 'structure'),
            ('field: [' + ', '.join('1' for _ in range(2100)) + ']', 'structure'),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            for content, reason in cases:
                with self.subTest(reason=reason):
                    path.write_text(content, encoding='utf-8')
                    with self.assertRaisesRegex(ConfigError, reason) as err:
                        load_yaml(path, 'unused')
                    self.assertNotIn('confidential-do-not-log', str(err.exception))

    def test_cli_failure_has_safe_diagnostic_no_provider_requests(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text('active_model: gpt\nactive_model: confidential-do-not-log\n')
            for entry in ('examples.readiness', 'examples.draft_check'):
                result = subprocess.run([sys.executable, '-m', entry, '--config', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                output = json.loads(result.stdout)
                self.assertEqual(output['error_code'], 'configuration_invalid')
                self.assertEqual(output['provider_requests'], 0)
                self.assertNotIn('confidential-do-not-log', result.stdout + result.stderr)

    def test_default_bundled_config_and_templates(self):
        for name in ('model_config.yaml', 'prompt_templates.yaml'):
            self.assertIsInstance(load_yaml(None, name), dict)
