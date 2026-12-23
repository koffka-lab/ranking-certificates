"""Build a new, offline replay tree from authorized evidence and portable code.

Verifies every original member before creating anything. Only the new tree
uses new code digests. The evidence package and original locks are preserved.
Always obtain the reference checksum through a separate trusted channel.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

HERE = Path(__file__).resolve().parent
CODE = HERE / 'experiments'


def digest(b):
    return hashlib.sha256(b).hexdigest()


def build(archive, destination, expected):
    if destination.exists() or destination.is_relative_to(HERE):
        raise ValueError("Choose a new directory outside the repository")
    with archive.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected.lower():
            raise ValueError('The supplied archive checksum does not match')
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('Manifest.json'))
        if set(manifest) | {'Manifest.json'} != set(z.namelist()) or len(manifest)+1 != len(z.namelist()):
            raise ValueError('Archive member mismatch')
        paths = set()
        for name, h in manifest.items():
            rel = PurePosixPath(name)
            if (not re.fullmatch(r'[a-zA-Z0-9_./-]+', name) or '..' in rel.parts or
                    rel.is_absolute() or name != str(rel) or name.lower() in paths or
                    not (destination / name).resolve().is_relative_to(destination) or
                    digest(z.read(name)) != h):
                raise ValueError('Invalid member or checksum', name)
            paths.add(name.lower())
        source = {n for n in manifest if n.endswith(('.py', '.ptx')) and not n.startswith('companion/')}
        supplied = {p.relative_to(CODE).as_posix() for p in CODE.rglob('*') if p.suffix in {'.py', '.ptx'}}
        if source != supplied or sum(n.endswith('.py') for n in source) != 192:
            raise ValueError('Code inventory differs from the reference')
        code = {n:(CODE/n).read_bytes().replace(b'\r\n', b'\n') for n in source}
        approved = {n:h for h,n in (s.split('  ',1) for s in (HERE/'EXPERIMENTS.sha256').read_text().splitlines())}
        if {'experiments/'+n:digest(b) for n,b in code.items()} != approved:
            raise ValueError('Portable code hashes do not match')
        replacements = {}
        for n in source:
            changed = digest(code[n])
            if replacements.setdefault(manifest[n],changed) != changed:
                raise ValueError('Ambiguous code translation', n)
        destination.mkdir(parents=True,exist_ok=False)
        new = {}
        updated = []
        for n in sorted(manifest):
            original = z.read(n)
            data = code.get(n,original)
            if n.endswith('.json') and b'.py"' in data:
                data = re.sub(rb'(?<=")[0-9a-f]{64}(?=")',
                              lambda m: replacements.get(m[0].decode(),m[0].decode()).encode(), data)
                if data != original:
                    updated.append(n)
            p = destination/n
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as out:
                out.write(data)
            new[n] = digest(data)
        (destination/'Manifest.json').write_text(json.dumps(new,sort_keys=True,indent=2)+'\n',encoding='utf8')
        audit = dict(original_archive=expected, sources=len(source), adapted_checks=updated,
                     identical_members=sum(new[n]==manifest[n] for n in manifest),
                     changed={n:[manifest[n],new[n]] for n in manifest if manifest[n]!=new[n]})
        (destination/'ReplayChanges.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
        print('Original checks passed. Prepared',len(new),'members with',len(updated),'updated code reference files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--sha256',required=True)
    args = parser.parse_args()
    build(args.archive.resolve(strict=True),args.destination.resolve(),args.sha256)
