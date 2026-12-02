# Copyright 2026 Google LLC.
# SPDX-License-Identifier: Apache-2.0

import ast
import inspect
import os
import pathlib
import shlex
import stat
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlparse


SOURCE = pathlib.Path(__file__).resolve().parents[2] / 'tests/integration/test_codex.py'
module = ast.parse(SOURCE.read_text())
selected = [node for node in module.body if isinstance(node, ast.FunctionDef)
            and node.name in {'successful_reads', 'capture_read_inventory'}]
namespace = dict(pathlib=pathlib, os=os, shlex=shlex, stat=stat,
                 unquote=unquote, urlparse=urlparse)
exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), namespace)
reads = namespace['successful_reads']


def event(path, output, *, status='completed', code=0, kind='unknown', raw=None):
    command = {'type': kind, 'cmd': raw or f'cat {shlex.quote(str(path))}'}
    if kind == 'read':
        command['path'] = str(path)
    return {'type': 'event_msg', 'payload': {'type': 'item_completed', 'item': {
        'type': 'CommandExecution', 'status': status, 'exit_code': code,
        'cwd': path.parent.as_uri(), 'parsed_cmd': [command],
        'aggregated_output': output,
    }}}


class ReadEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = pathlib.Path(self.directory.name).resolve()
        self.guide = self.root / 'installed' / 'guide with spaces.md'
        self.guide.parent.mkdir()
        self.contents = '# Guide\n' + 'Required complete instructions.\n' * 20
        self.guide.write_text(self.contents)
        self.inventory = {self.guide: self.contents}

    def observe(self, trace, expected=None):
        observed = []
        armed = [True]

        def audit(name, args):
            if armed[0] and name == 'open':
                observed.append(str(args[0]))

        sys.addaudithook(audit)
        try:
            if len(inspect.signature(reads).parameters) == 1:
                result = reads(trace)
            else:
                result = reads(trace, self.inventory if expected is None else expected)
        finally:
            armed[0] = False
        self.assertEqual(observed, [], 'trace processing reopened a host file')
        return result

    def capture(self, paths):
        self.assertIn('capture_read_inventory', namespace,
                      'trusted bounded inventory capture is absent')
        return namespace['capture_read_inventory'](self.guide.parent, paths)

    def test_failed_event_never_reopens_or_credits_outside_canary(self):
        canary = self.root / 'host-canary.md'
        canary.write_text('outside fixture only\n')
        trace = [event(canary, 'outside fixture only\n', status='failed', code=1)]
        self.assertEqual(self.observe(trace), set())

    def test_successful_event_cannot_select_outside_inventory(self):
        canary = self.root / 'host-canary.md'
        canary.write_text(self.contents)
        self.assertEqual(self.observe([event(canary, self.contents)]), set())

    def test_complete_single_read_credits_both_native_command_classes(self):
        for kind in ['read', 'unknown']:
            with self.subTest(kind=kind):
                self.assertEqual(self.observe([event(self.guide, self.contents, kind=kind)]),
                                 {self.guide})

    def test_ambiguous_failed_truncated_and_mismatched_operations_do_not_count(self):
        raw = f'cat {shlex.quote(str(self.guide))}'
        cases = [
            event(self.guide, self.contents, status='failed', code=0),
            event(self.guide, self.contents, code=1),
            event(self.guide, self.contents, code=False),
            event(self.guide, self.contents[:200]),
            event(self.guide, 'forged prefix\n' + self.contents),
            event(self.guide, self.contents, raw='pwd; ' + raw),
            event(self.guide, self.contents, raw=raw + ' && true'),
            event(self.guide, self.contents, raw=raw + ' | head'),
            event(self.guide, self.contents, raw=raw + ' /missing'),
            event(self.guide, self.contents, raw='printf ' + shlex.quote(self.contents)),
            event(self.guide, self.contents, kind='search'),
        ]
        mismatch = event(self.guide, self.contents, kind='read')
        mismatch['payload']['item']['parsed_cmd'][0]['path'] = str(self.root / 'different')
        cases.append(mismatch)
        multiple = event(self.guide, self.contents)
        multiple['payload']['item']['parsed_cmd'].append({'type': 'unknown', 'cmd': 'true'})
        cases.append(multiple)
        for index, value in enumerate(cases):
            with self.subTest(case=index):
                self.assertEqual(self.observe([value]), set())

    def test_observer_uses_snapshot_without_reopening_the_source(self):
        self.guide.unlink()
        self.assertEqual(self.observe([event(self.guide, self.contents)]), {self.guide})

    def test_inventory_captures_complete_regular_file_before_dispatch(self):
        captured = self.capture([self.guide.name])
        self.assertEqual(captured, {self.guide: self.contents})
        self.guide.write_text('changed after snapshot\n')
        self.assertEqual(captured[self.guide], self.contents)

    def test_inventory_refuses_escaping_symlink_nonregular_and_oversize_entries(self):
        outside = self.root / 'outside.md'
        outside.write_text('outside\n')
        link = self.guide.parent / 'link.md'
        link.symlink_to(outside)
        directory_link = self.guide.parent / 'linked'
        directory_link.symlink_to(self.root, target_is_directory=True)
        hardlink = self.guide.parent / 'hardlink.md'
        hardlink_target = self.root / 'hardlink-target.md'
        hardlink_target.write_text('separate hardlink fixture\n')
        os.link(hardlink_target, hardlink)
        oversized = self.guide.parent / 'large.md'
        oversized.write_bytes(b'x' * (2 * 1024 * 1024))
        folder = self.guide.parent / 'folder'
        folder.mkdir()
        pipe = self.guide.parent / 'pipe'
        os.mkfifo(pipe)
        cases = ['../outside.md', str(outside), 'link.md', 'linked/outside.md',
                 'hardlink.md', 'large.md', 'folder', 'pipe']
        for value in cases:
            with self.subTest(path=value):
                with self.assertRaises((OSError, ValueError)):
                    self.capture([value])

    def test_inventory_rejects_empty_files_duplicates_and_symlink_root(self):
        empty = self.guide.parent / 'empty.md'
        empty.write_text('')
        for names in [['empty.md'], [self.guide.name, self.guide.name], []]:
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    self.capture(names)
        alias = self.root / 'aliased-root'
        alias.symlink_to(self.guide.parent, target_is_directory=True)
        with self.assertRaises((ValueError, OSError)):
            namespace['capture_read_inventory'](alias, [self.guide.name])


if __name__ == '__main__':
    unittest.main()
