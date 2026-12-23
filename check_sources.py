"""Offline inventory, syntax, checksum and directory configuration tests."""
import ast
import hashlib
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check():
    expected = {}
    for s in (HERE/'EXPERIMENTS.sha256').read_text().splitlines():
        digest, name = s.split('  ', 1)
        require(name not in expected, name)
        expected[name] = digest
    paths = sorted(p for p in (HERE/'experiments').rglob('*')
                   if p.is_file() and p.suffix in {'.py', '.ptx'})
    require(sum(p.suffix=='.py' for p in paths)==192 and len(paths)==201, 'Unexpected source count')
    require({p.relative_to(HERE).as_posix() for p in paths}==set(expected), 'Source list differs')
    helpers = 0
    for path in paths:
        name = path.relative_to(HERE).as_posix()
        raw = path.read_bytes().replace(b'\r\n',b'\n')
        require(hashlib.sha256(raw).hexdigest()==expected[name], name)
        s = raw.decode('utf-8')
        require('\x00' not in s and not re.search(r'(?im)[a-z]:[\\/]|/(?:home|users)/|\\\\[a-z0-9_.$-]+\\[a-z0-9_.$-]+\\',s),name)
        if path.suffix == '.ptx':
            require('.visible .entry' in s and '.file ' not in s, name)
            continue
        tree = ast.parse(s, filename=name)
        compile(tree, name, 'exec')
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name=='_directory':
                scope = {}
                exec(compile(ast.Module([node],type_ignores=[]),name,'exec'),scope)
                fn = scope['_directory']
                with tempfile.TemporaryDirectory() as td:
                    with patch.dict(os.environ,{'CHECK_ROOT':str(Path(td).resolve())}):
                        require(fn('CHECK_ROOT')==Path(td).resolve(),name)
                    for invalid in ('', 'relative'):
                        with patch.dict(os.environ,{'CHECK_ROOT':invalid}):
                            try:
                                fn('CHECK_ROOT')
                            except RuntimeError:
                                continue
                            raise AssertionError(name)
                helpers += 1
    print('Checksums and compilation passed for 192 Python scripts. Verified 9 PTX sources.')
    print('Directory helper tests passed in', helpers, 'modules.')


if __name__=='__main__':
    check()
