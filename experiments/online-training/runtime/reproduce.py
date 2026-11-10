"""Validate archived bytes and recreate historical path layout without root aliases.

This prepares a view; it never launches a GPU study unless a script is supplied.
Archived manifests are immutable. --manifest writes a labelled path-only copy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ONLINE = Path(__file__).resolve().parents[1]
REPO = ONLINE.parents[1]
PREFIX = 'experiments/online-training/'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mappings():
    return json.loads((ONLINE/'PATH_MAP.json').read_text())['files']


def canonical(value):
    """Resolve repository-relative or historical absolute paths across checkouts."""
    value = str(value)
    marker = '/experiments/'
    relative = 'experiments/' + value.split(marker, 1)[1] if marker in value else value
    for row in mappings():
        if relative == row['old']:
            return REPO/row['new']
    if relative.startswith('experiments/'):
        return REPO/relative
    if '/' not in relative and (ONLINE/'runtime/legacy'/relative).exists():
        return ONLINE/'runtime/legacy'/relative
    return Path(value)


def verify():
    checked = 0
    for row in mappings():
        path = REPO/row['new']
        if not path.is_file():
            raise ValueError('missing mapped file: '+str(path))
        # Navigation is deliberately revised; its original hash remains provenance.
        if path.name != 'README.md' and digest(path) != row['sha256']:
            raise ValueError('mapped bytes changed: '+str(path))
        checked += 1
    return checked


def verify_manifest(manifest):
    """Enforce recognizable recorded source/checkpoint hash dictionaries."""
    data = json.loads(Path(manifest).read_text())
    checked = []
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) and (key.endswith('.py') or '/' in key):
                    path = canonical(key)
                    if not path.is_file() or digest(path) != value:
                        raise ValueError('historical manifest hash mismatch or unavailable snapshot: '+key)
                    checked.append(key)
                else:
                    visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
    visit(data)
    checkpoints = data.get('checkpoints', {})
    if isinstance(checkpoints, dict):
        for key, expected in data.get('checkpoint_sha256', {}).items() if isinstance(data.get('checkpoint_sha256'), dict) else []:
            path = canonical(checkpoints[key])
            if not path.is_file() or digest(path) != expected:
                raise ValueError('historical checkpoint hash mismatch: '+str(path))
            checked.append(str(path))
    return checked


def make_view(directory):
    view = Path(directory).resolve()
    view.mkdir(parents=True, exist_ok=True)
    def link(dest, target):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() and dest.resolve() != Path(target).resolve():
            dest.unlink()
        if not dest.exists() and not dest.is_symlink():
            dest.symlink_to(target)
    for p in REPO.iterdir():
        if p.name != 'experiments':
            link(view/p.name, p)
    for p in (REPO/'experiments').iterdir():
        if p.name != 'online-training':
            link(view/'experiments'/p.name, p)
    oldroot = view/PREFIX
    oldroot.mkdir(parents=True, exist_ok=True)
    # Mapped individual files precede directory links so old results/ trees work.
    for row in mappings():
        link(view/row['old'], REPO/row['new'])
    for p in ONLINE.iterdir():
        if p.name not in ('PATH_MAP.json', '__pycache__'):
            link(oldroot/p.name, p)
    return view


def remap_manifest(manifest, view):
    verify_manifest(manifest)
    original = Path(manifest).resolve()
    def replace(obj):
        if isinstance(obj, str):
            marker = '/experiments/'
            if marker in obj and obj.startswith('/'):
                return str(view/'experiments'/obj.split(marker, 1)[1])
            return obj
        if isinstance(obj, dict):
            return {replace(k): replace(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [replace(v) for v in obj]
        return obj
    output = view/'PATH_REMAPPED_MANIFEST.json'
    output.write_text(json.dumps(replace(json.loads(original.read_text())), indent=2)+'\n')
    (view/'PATH_REMAPPED_MANIFEST_PROVENANCE.json').write_text(json.dumps(dict(
        original=str(original), original_sha256=digest(original),
        copy=str(output), copy_sha256=digest(output),
        change='Only absolute repository path strings/keys remapped into temporary view; all recorded hash values retained.'), indent=2)+'\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', type=Path, help='Persistent compatibility view directory; defaults to a fresh /tmp directory')
    parser.add_argument('--manifest', type=Path, help='Validate recorded source/checkpoint hashes and create labelled path-remapped copy')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('script', nargs='?', help='Archived Python basename, e.g. test_budget.py; remaining arguments pass unchanged')
    args, rest = parser.parse_known_args()
    checked = verify()
    if args.verify_only:
        if args.manifest:
            verify_manifest(canonical(args.manifest))
        print(f'Validated {checked} mapped files.')
        return
    view = make_view(args.view or tempfile.mkdtemp(prefix='online-experiment-view-'))
    print('Historical layout view: '+str(view), flush=True)
    if args.manifest:
        print('Labelled path-only manifest copy: '+str(remap_manifest(canonical(args.manifest), view)), flush=True)
    if args.script:
        script = ONLINE/'runtime/legacy'/args.script
        if Path(args.script).name != args.script or not script.is_file():
            raise ValueError('script must name an archived Python file')
        env = os.environ.copy()
        env['PYTHONPATH'] = str(script.parent)+os.pathsep+env.get('PYTHONPATH', '')
        raise SystemExit(subprocess.call([sys.executable, str(script), *rest], cwd=view, env=env))


if __name__ == '__main__':
    main()
