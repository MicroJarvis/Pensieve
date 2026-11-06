#!/usr/bin/env python3
"""Observe typed TrainConfig member references in an admitted production AST.

Uses system libclang through its stable C API. No regex-based member inference,
C++ algorithm copy, third-party Python package, or Rust runtime dependency.
Each invocation creates a new external evidence directory; no build is modified.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import reference_build as reference

MAX_SOURCE = 2 << 20


class String(C.Structure):
    _fields_ = [('data', C.c_void_p), ('flags', C.c_uint)]


class Cursor(C.Structure):
    _fields_ = [('kind', C.c_int), ('xdata', C.c_int), ('data', C.c_void_p * 3)]


class Location(C.Structure):
    _fields_ = [('data', C.c_void_p * 2), ('integer', C.c_uint)]


class Range(C.Structure):
    _fields_ = [('data', C.c_void_p * 2), ('begin', C.c_uint), ('end', C.c_uint)]


class Clang:
    def __init__(self, path):
        self.library = C.CDLL(str(path))
        def bind(name, result, arguments):
            fn = getattr(self.library, 'clang_' + name)
            fn.restype, fn.argtypes = result, arguments
            setattr(self, name, fn)
        bind('getCString', C.c_char_p, [String])
        bind('disposeString', None, [String])
        bind('getClangVersion', String, [])
        bind('getCursorSpelling', String, [Cursor])
        bind('getCursorKindSpelling', String, [C.c_int])
        bind('getCursorReferenced', Cursor, [Cursor])
        bind('getCursorSemanticParent', Cursor, [Cursor])
        bind('getCursorLocation', Location, [Cursor])
        bind('getCursorExtent', Range, [Cursor])
        bind('getRangeStart', Location, [Range])
        bind('getRangeEnd', Location, [Range])
        bind('getExpansionLocation', None, [Location, C.POINTER(C.c_void_p),
            C.POINTER(C.c_uint), C.POINTER(C.c_uint), C.POINTER(C.c_uint)])
        bind('getFileName', String, [C.c_void_p])
        bind('createIndex', C.c_void_p, [C.c_int, C.c_int])
        bind('disposeIndex', None, [C.c_void_p])
        bind('parseTranslationUnit', C.c_void_p, [C.c_void_p, C.c_char_p,
            C.POINTER(C.c_char_p), C.c_int, C.c_void_p, C.c_uint, C.c_uint])
        bind('disposeTranslationUnit', None, [C.c_void_p])
        bind('getTranslationUnitCursor', Cursor, [C.c_void_p])
        bind('visitChildren', C.c_uint, [Cursor, C.c_void_p, C.c_void_p])
        bind('getNumDiagnostics', C.c_uint, [C.c_void_p])
        bind('getDiagnostic', C.c_void_p, [C.c_void_p, C.c_uint])
        bind('getDiagnosticSeverity', C.c_uint, [C.c_void_p])
        bind('formatDiagnostic', String, [C.c_void_p, C.c_uint])
        bind('disposeDiagnostic', None, [C.c_void_p])
        self.index = self.createIndex(0, 0)
        self.kinds = {}

    def text(self, value):
        raw = self.getCString(value)
        result = raw.decode('utf-8') if raw else ''
        self.disposeString(value)
        return result

    def name(self, cursor):
        return self.text(self.getCursorSpelling(cursor))

    def kind(self, cursor):
        if cursor.kind not in self.kinds:
            self.kinds[cursor.kind] = self.text(self.getCursorKindSpelling(cursor.kind))
        return self.kinds[cursor.kind]

    def position(self, location):
        file = C.c_void_p()
        line, column, offset = C.c_uint(), C.c_uint(), C.c_uint()
        self.getExpansionLocation(location, C.byref(file), C.byref(line),
                                  C.byref(column), C.byref(offset))
        path = Path(self.text(self.getFileName(file))).resolve(strict=True) if file.value else None
        return path, line.value, column.value, offset.value

    def children(self, cursor):
        result = []
        @C.CFUNCTYPE(C.c_uint, Cursor, Cursor, C.c_void_p)
        def visitor(child, _parent, _data):
            result.append(child)
            return 1  # CXChildVisit_Continue; Python owns the ancestry stack.
        self.visitChildren(cursor, visitor, None)
        return result


def analyze(clang, source, entry, resource_dir):
    args = list(entry.get('arguments') or shlex.split(entry['command']))[1:]
    index = args.index('-o')
    del args[index:index + 2]
    args.remove('-c')
    args.remove(entry['file'])
    args.extend(['-resource-dir', str(resource_dir)])
    raw_args = [arg.encode() for arg in args]
    tu = clang.parseTranslationUnit(clang.index, entry['file'].encode(),
        (C.c_char_p * len(raw_args))(*raw_args), len(raw_args), None, 0, 0)
    if not tu:
        raise ValueError('libclang did not produce a translation unit')
    try:
        diagnostics = []
        for i in range(clang.getNumDiagnostics(tu)):
            diag = clang.getDiagnostic(tu, i)
            severity = clang.getDiagnosticSeverity(diag)
            message = clang.text(clang.formatDiagnostic(diag, 0))
            clang.disposeDiagnostic(diag)
            diagnostics.append({'severity': severity, 'message': message})
        if any(d['severity'] >= 3 for d in diagnostics):
            raise ValueError('AST parse error: ' + str(diagnostics))
        records, declarations, source_bytes = [], {}, {}
        def content(path):
            if path not in source_bytes:
                if path.stat().st_size > MAX_SOURCE:
                    raise ValueError('source file exceeds scanner budget')
                source_bytes[path] = path.read_bytes()
            return source_bytes[path]
        def extent(cursor):
            span = clang.getCursorExtent(cursor)
            path, line, col, start = clang.position(clang.getRangeStart(span))
            end_path, end_line, _, end = clang.position(clang.getRangeEnd(span))
            if path is None or path != end_path or not path.is_relative_to(source):
                return None
            data = content(path)
            if start > end or end > len(data):
                raise ValueError('invalid libclang source extent')
            return dict(path=str(path.relative_to(source)), line=line, column=col,
                        end_line=end_line, begin=start, end=end,
                        text=data[start:end].decode('utf-8'))
        functions = {'FunctionDecl', 'CXXMethod', 'Constructor', 'Destructor', 'FunctionTemplate'}
        controls = {'IfStmt', 'ForStmt', 'WhileStmt', 'DoStmt', 'SwitchStmt',
                    'ConditionalOperator', 'CXXForRangeStmt'}
        def walk(cursor, owner, context, parent=None, depth=0):
            if depth > 512:
                raise ValueError('AST nesting exceeds scanner budget')
            path, line, _, _ = clang.position(clang.getCursorLocation(cursor))
            if path is None or not path.is_relative_to(source / 'src'):
                return
            kind = clang.kind(cursor)
            if kind in functions:
                semantic = clang.getCursorSemanticParent(cursor)
                scope = '' if clang.kind(semantic) == 'TranslationUnit' else clang.name(semantic)
                owner = (scope + '::' if scope else '') + clang.name(cursor)
            if kind == 'FieldDecl' and clang.name(clang.getCursorSemanticParent(cursor)) == 'TrainConfig':
                declarations[clang.name(cursor)] = {'field': clang.name(cursor)}
            if kind == 'MemberRefExpr':
                referenced = clang.getCursorReferenced(cursor)
                if clang.kind(referenced) == 'FieldDecl' and clang.name(clang.getCursorSemanticParent(referenced)) == 'TrainConfig':
                    span = extent(cursor)
                    if span:
                        parent_span = extent(parent) if parent is not None else None
                        record = dict(field=clang.name(referenced), function=owner,
                                      expression=span, conditions=context)
                        if parent_span:
                            record['parent'] = dict(kind=clang.kind(parent), **parent_span)
                        records.append(record)
            children = clang.children(cursor)
            for index, child in enumerate(children):
                extra = []
                if kind in controls:
                    span = extent(cursor)
                    child_span = extent(child)
                    if span and child_span:
                        # The child ordinal and complete AST control span retain
                        # exact syntax without guessing whether a path is taken.
                        # Limit embedded condition text; the source snippet below
                        # still binds the complete enclosing control by hash.
                        control = dict(kind=kind, child_ordinal=index, path=span['path'],
                            line=span['line'], begin=span['begin'], end=span['end'],
                            source_sha256=hashlib.sha256(span['text'].encode()).hexdigest())
                        header_end = min(span['end'], children_extent_begin(clang, children[-1], span['end']))
                        control['header'] = content(path)[span['begin']:header_end].decode()[:1024]
                        extra = [control]
                walk(child, owner, context + extra, cursor, depth + 1)
        for cursor in clang.children(clang.getTranslationUnitCursor(tu)):
            walk(cursor, '', [])
        return records, declarations, source_bytes, diagnostics, args
    finally:
        clang.disposeTranslationUnit(tu)


def children_extent_begin(clang, child, fallback):
    try:
        return clang.position(clang.getRangeStart(clang.getCursorExtent(child)))[3]
    except (OSError, ValueError):
        return fallback


def build(base, out, libclang):
    base, out, libclang = base.resolve(strict=True), out.resolve(), libclang.resolve(strict=True)
    if out.is_relative_to(reference.WORKSPACE) or out.is_relative_to(base):
        raise ValueError('output must be outside workspace and admitted build')
    receipt = reference.check_receipt(base)
    out.mkdir(mode=0o700, exist_ok=False)
    source = base / 'source'
    production = set(receipt['production_link'])
    database = reference.read_json(source / 'build/compile_commands.json')
    entries = []
    for entry in database:
        file = Path(entry['file']).resolve(strict=True)
        if not file.is_relative_to(source / 'src'):
            continue
        output = Path(entry['output']).relative_to(entry['directory']).as_posix()
        if output in production and 'TrainConfig' in file.read_text():
            entries.append(entry)
    expected = {'src/app/TrainerCore.cpp', 'src/app/cli/main.cpp',
                'src/checkpoint/Resume.cpp', 'src/checkpoint/SplatMerge.cpp'}
    actual = {str(Path(e['file']).resolve().relative_to(source)) for e in entries}
    if actual != expected:
        raise ValueError('production TrainConfig translation units changed: ' + str(actual))
    resource_dir = Path(subprocess.check_output([(entries[0].get('arguments') or shlex.split(entries[0]['command']))[0], '-print-resource-dir'], text=True).strip()).resolve(strict=True)
    clang = Clang(libclang)
    all_records, declarations, sources, units = {}, {}, {}, []
    try:
        for entry in sorted(entries, key=lambda e: e['file']):
            records, fields, data, diagnostics, args = analyze(clang, source, entry, resource_dir)
            label = str(Path(entry['file']).resolve().relative_to(source))
            declarations.update(fields)
            sources.update(data)
            for record in records:
                identity = json.dumps(record, sort_keys=True)
                if identity not in all_records:
                    all_records[identity] = dict(record, translation_units=[])
                all_records[identity]['translation_units'].append(label)
            units.append(dict(source=label, args=args, diagnostics=diagnostics))
            print(label, len(records), 'references', flush=True)
        observed = sorted(all_records.values(), key=lambda r: (
            r['field'], r['expression']['path'], r['expression']['begin'], r['function']))
        for i, record in enumerate(observed):
            record['id'] = f'ref-{i:04}'
        controls = {}
        for record in observed:
            normalized = []
            for control in record['conditions']:
                child_ordinal = control['child_ordinal']
                control = {k: v for k, v in control.items() if k != 'child_ordinal'}
                key = json.dumps(control, sort_keys=True)
                if key not in controls:
                    controls[key] = dict(control, id=f'control-{len(controls):04}')
                normalized.append(dict(control=controls[key]['id'], child_ordinal=child_ordinal))
            record['conditions'] = normalized
            # The source snapshot supplies exact parent text without repeating
            # generated macro bodies or whole if statements for each field.
            if 'parent' in record:
                record['parent'].pop('text', None)
        used_sources = {r['expression']['path'] for r in observed}
        used_sources |= {r['parent']['path'] for r in observed if 'parent' in r}
        used_sources |= {c['path'] for c in controls.values()}
        # Complete source snapshots enable ordinary Rust checks without C++.
        # Source bytes are small reference evidence, never runtime dependencies.
        snapshot = {str(p.relative_to(source)): {
            'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'text': data.decode()} for p, data in sorted(sources.items()) if str(p.relative_to(source)) in used_sources}
        license_bytes = (source / 'LICENSE').read_bytes()
        capture = dict(license=dict(sha256=hashlib.sha256(license_bytes).hexdigest(), text=license_bytes.decode()), schema='spirula.train-config-ast.v1', version=1,
            reference_commit=reference.PIN, profile='production-headless-vulkan-host-ast',
            declarations=list(declarations), references=observed, controls=list(controls.values()), sources=snapshot,
            provenance=dict(base_receipt=reference.fingerprint(base / 'receipt.json'),
                scanner=reference.fingerprint(Path(__file__)), libclang=reference.fingerprint(libclang),
                libclang_version=clang.text(clang.getClangVersion())),
            translation_units=sorted(actual))
        reference.save_json(out / 'capture.json', capture)
        reference.check_receipt(base)
        reference.save_json(out / 'evidence.json', dict(base=str(base), root=str(out),
            base_receipt=reference.fingerprint(base / 'receipt.json'),
            libclang=reference.fingerprint(libclang), libclang_version=clang.text(clang.getClangVersion()),
            resource_dir=str(resource_dir), units=units,
            scanner=reference.fingerprint(Path(__file__)), capture=reference.fingerprint(out / 'capture.json')))
        print(json.dumps({'fields': len(declarations), 'references': len(observed),
                          'sources': len(snapshot), 'capture': reference.fingerprint(out / 'capture.json')}))
    finally:
        clang.disposeIndex(clang.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--libclang', type=Path, required=True)
    args = parser.parse_args()
    build(args.base, args.out, args.libclang)


if __name__ == '__main__':
    main()
