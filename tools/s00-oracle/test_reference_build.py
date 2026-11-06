"""Receipt rejection tests use tiny files, never a C++ compiler or GPU."""
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import reference_build as gate


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='s00-build-test-')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / 'bundle with spaces'
        self.source = self.root / 'source'
        self.build = self.source / 'build'
        self.build.mkdir(parents=True)
        self.alias = self.base / 'alias'
        self.alias.symlink_to(self.source, target_is_directory=True)
        self.identity = {'scope': 'source_only', 'commit': gate.PIN, 'tree': 'fixture-tree'}
        self.mock_source = patch.object(gate, 'source_identity', return_value=self.identity)
        self.source_mock = self.mock_source.start()
        self.addCleanup(self.mock_source.stop)

        self.main = 'CMakeFiles/spirula.dir/src/app/Main.cpp.o'
        trainer = 'CMakeFiles/csrc_portable.dir/src/app/TrainerCore.cpp.o'
        entries = []
        for source, obj in [('src/app/Main.cpp', self.main), ('src/app/TrainerCore.cpp', trainer)]:
            self.write(self.source / source, 'production source')
            self.write(self.build / obj, 'production object')
            entries.append({'file': str(self.alias / source),
                            'directory': str(self.alias / 'build'),
                            'command': shlex.join(['/usr/bin/c++', '-o', obj, '-c', str(self.alias / source)])})
        self.write(self.build / 'compile_commands.json', json.dumps(entries))
        self.write(self.build / 'CMakeCache.txt',
                   'CMAKE_HOME_DIRECTORY:INTERNAL=' + str(self.alias) + '\n'
                   'CMAKE_BUILD_TYPE:STRING=Release\nSS_BACKEND:STRING=vulkan\n')
        self.write(self.build / 'spirv/example.spv', 'shader')
        self.write(self.build / 'vk_shaders_embedded.cpp', 'generated embedding')
        self.write(self.build / 'libbackend.a', 'production library')
        self.write(self.build / 'spirula', 'production CLI')
        self.write(self.root / 'observer.o', 'observer entry object')
        self.write(self.root / 'observer', 'observer executable')
        self.write(self.root / 'observer.cpp', 'observer source')
        external = self.base / 'sdk with spaces/header.h'
        self.write(external, 'system dependency')
        self.external = external
        link = ['/usr/bin/c++', self.main, trainer, 'libbackend.a', '-o', 'spirula']
        self.write(self.root / 'ninja-commands.log', ': && ' + shlex.join(link) + ' && :\n')
        self.write(self.root / 'ninja-deps.log', self.main + ': #deps 2 (VALID)\n'
                   '    ' + str(self.alias / 'src/app/Main.cpp') + '\n'
                   '    ' + str(external) + '\n\n')
        self.write(self.root / 'ninja-inputs.log', 'libbackend.a\n')
        self.write(self.root / 'observer.d', 'observer: ' + str(self.root / 'observer.cpp').replace(' ', '\\ ') + '\n')
        _, counts = gate.inspect_build(self.root)
        observer_link = link.copy()
        observer_link[observer_link.index(self.main)] = str(self.root / 'observer.o')
        observer_link[observer_link.index('-o') + 1] = str(self.root / 'observer')
        self.record = {'schema': gate.SCHEMA, 'root': str(self.root), 'source_alias': str(self.alias),
                       'source_identity': self.identity, 'counts': counts,
                       'cli': 'source/build/spirula', 'observer': 'observer',
                       'production_link': link, 'observer_link': observer_link,
                       'external': gate.bounded_files([external]),
                       'allowed_dependency_roots': [str(external.parent)],
                       'consumed_external': gate.consumed_dependencies(self.root, [external.parent]),
                       'inventory': gate.owned_inventory(self.root)}
        gate.save_json(self.root / 'receipt.json', self.record)

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)

    def rewrite_record(self):
        (self.root / 'receipt.json').write_text(json.dumps(self.record))

    def test_alias_spaces_and_actual_object_set_are_accepted(self):
        record = gate.check_receipt(self.root, self.root / 'observer')
        self.assertEqual(record['counts']['objects'], 2)
        self.assertEqual(record['counts']['spirv_blobs'], 1)

    def test_wrong_selected_binary_and_changed_source_identity_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'selected binary'):
            gate.check_receipt(self.root, self.build / 'spirula')
        self.source_mock.return_value = {'commit': 'wrong commit'}
        with self.assertRaisesRegex(ValueError, 'source identity'):
            gate.check_receipt(self.root)

    def test_same_size_binary_and_object_replacement_are_rejected(self):
        for path in (self.root / 'observer', self.build / self.main):
            original = path.read_bytes()
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            with self.assertRaisesRegex(ValueError, 'inventory changed'):
                gate.check_receipt(self.root)
            path.write_bytes(original)

    def test_missing_or_extra_object_and_shader_are_rejected(self):
        path = self.build / 'spirv/example.spv'
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'shader'):
            gate.check_receipt(self.root)
        self.write(path, 'shader')
        self.write(self.build / 'stale.o', 'old object')
        with self.assertRaisesRegex(ValueError, 'actual object set'):
            gate.check_receipt(self.root)

    def test_wrong_cache_source_and_compile_source_are_rejected(self):
        cache = self.build / 'CMakeCache.txt'
        original = cache.read_text()
        cache.write_text(original.replace(str(self.alias), str(self.base)))
        with self.assertRaisesRegex(ValueError, 'cache source root'):
            gate.check_receipt(self.root)
        cache.write_text(original)
        database = self.build / 'compile_commands.json'
        entries = json.loads(database.read_text())
        entries[0]['command'] = entries[0]['command'].replace('Main.cpp', 'TrainerCore.cpp')
        database.write_text(json.dumps(entries))
        with self.assertRaisesRegex(ValueError, 'command source differs'):
            gate.check_receipt(self.root)

    def test_changed_external_dependency_or_undeclared_include_is_rejected(self):
        self.external.write_text('modified dependency')
        with self.assertRaisesRegex(ValueError, 'dependency bytes changed'):
            gate.check_receipt(self.root)
        self.external.write_text('system dependency')
        outsider = self.base / 'not declared/header.h'
        self.write(outsider, 'undeclared')
        with (self.root / 'ninja-deps.log').open('a') as stream:
            stream.write('    ' + str(outsider) + '\n')
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            gate.consumed_dependencies(self.root, [self.external.parent])

    def test_symlink_escape_and_retargeted_source_alias_are_rejected(self):
        file = self.build / self.main
        file.unlink()
        file.symlink_to(self.external)
        with self.assertRaisesRegex(ValueError, 'escapes owned tree|actual object set'):
            gate.check_receipt(self.root)
        self.alias.unlink()
        self.alias.symlink_to(self.base, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'source alias'):
            gate.check_receipt(self.root)

    def test_missing_receipt_empty_inventory_and_wrong_link_cannot_certify(self):
        self.record['inventory'] = {}
        self.rewrite_record()
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            gate.check_receipt(self.root)
        self.record['observer_link'][1] = str(self.build / self.main)
        self.rewrite_record()
        with self.assertRaisesRegex(ValueError, 'object substitution'):
            gate.check_receipt(self.root)
        (self.root / 'receipt.json').unlink()
        with self.assertRaises(FileNotFoundError):
            gate.check_receipt(self.root)

    def test_hash_and_json_budgets_reject_before_payload_read(self):
        with patch.object(gate, 'MAX_TOTAL', 1):
            with self.assertRaisesRegex(ValueError, 'byte budget'):
                gate.bounded_files([self.external])
        with patch.object(gate, 'MAX_JSON', 1):
            with self.assertRaisesRegex(ValueError, 'JSON exceeds'):
                gate.read_json(self.root / 'receipt.json')

    def test_only_pinned_stamp_less_lint_nodes_can_be_missing(self):
        log = self.root / 'ninja-inputs.log'
        with log.open('a') as stream:
            stream.write('CMakeFiles/ss_check_comment_length\nCMakeFiles/ss_check_winmacro\n')
        self.assertTrue(gate.consumed_dependencies(self.root, [self.external.parent]))
        with log.open('a') as stream:
            stream.write('CMakeFiles/unknown-missing-input\n')
        with self.assertRaises(FileNotFoundError):
            gate.consumed_dependencies(self.root, [self.external.parent])

    def test_argv_preserves_spaces_and_metacharacters_without_shell(self):
        log = self.base / 'command with spaces.log'
        commands = []
        values = ['a path with spaces', 'literal;$(exit 99)', 'quote"value']
        gate.run([sys.executable, '-c', 'import json,sys;print(json.dumps(sys.argv[1:]))', *values],
                 log, cwd=self.base, commands=commands)
        self.assertEqual(json.loads(log.read_text()), values)
        self.assertEqual(commands[0]['argv'][-3:], values)


if __name__ == '__main__':
    unittest.main()
