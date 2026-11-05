"""Capture path rejection must precede source/build/output mutation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BUILD = Path(__file__).resolve().parents[1] / 'build.py'


@unittest.skipUnless(sys.platform == 'darwin', 'macOS offline observer profile')
class CapturePaths(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='eval-path-proof-')
        self.root = Path(self.temporary.name)
        self.reference = self.root / 'reference'
        self.reference.mkdir()
        self.env = os.environ.copy()
        self.env.pop('SPIRULA_REFERENCE_REPO', None)

    def tearDown(self):
        self.temporary.cleanup()

    def command(self, *args):
        return subprocess.run([sys.executable, str(BUILD), *map(str, args)],
                              capture_output=True, text=True, env=self.env)

    def test_missing_reference_does_not_create_root(self):
        root = self.root / 'new'
        result = self.command('--root', root, '--out', self.root / 'out.json')
        self.assertEqual(result.returncode, 2)
        self.assertFalse(root.exists())

    def test_existing_unowned_root_is_preserved(self):
        root = self.root / 'unowned'
        root.mkdir()
        marker = root / 'user.txt'
        marker.write_text('keep')
        for flags in [[], ['--reuse']]:
            result = self.command('--repo', self.reference, '--root', root,
                                  '--out', self.root / 'out.json', *flags)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(marker.read_text(), 'keep')
            self.assertEqual(list(root.iterdir()), [marker])

    def test_reference_root_and_canonical_symlink_parent_rejected(self):
        alias = self.root / 'alias'
        alias.symlink_to(self.reference, target_is_directory=True)
        for root in [self.reference / 'new', alias / 'new']:
            result = self.command('--repo', self.reference, '--root', root,
                                  '--out', self.root / 'out.json')
            self.assertEqual(result.returncode, 2)
            self.assertFalse((self.reference / 'new').exists())

    def test_existing_output_needs_explicit_replace(self):
        output = self.root / 'out.json'
        output.write_text('{"user":"keep"}')
        root = self.root / 'new'
        result = self.command('--repo', self.reference, '--root', root, '--out', output)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(root.exists())
        self.assertEqual(output.read_text(), '{"user":"keep"}')

    def test_output_symlink_and_reference_output_rejected(self):
        target = self.reference / 'data.json'
        target.write_text('{"user":"keep"}')
        alias = self.root / 'out.json'
        alias.symlink_to(target)
        for output in [target, alias]:
            result = self.command('--repo', self.reference, '--root', self.root / 'new',
                                  '--out', output, '--replace-output')
            self.assertEqual(result.returncode, 2)
            self.assertEqual(target.read_text(), '{"user":"keep"}')

    def test_failed_capture_preserves_existing_output(self):
        output = self.root / 'out.json'
        output.write_text('{"user":"keep"}')
        result = self.command('--repo', self.reference, '--root', self.root / 'new',
                              '--out', output, '--replace-output')
        self.assertNotEqual(result.returncode, 0)  # fake reference is not a Git repo
        self.assertEqual(output.read_text(), '{"user":"keep"}')


if __name__ == '__main__':
    unittest.main()
