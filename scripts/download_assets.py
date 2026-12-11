#!/usr/bin/env python3
"""Download release assets, verify SHA-256, and safely extract dataset archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe_extract(archive, destination):
    destination = destination.resolve()
    with tarfile.open(archive, 'r:gz') as source:
        for member in source.getmembers():
            path = (destination / member.name).resolve()
            if not path.is_relative_to(destination) or not (member.isfile() or member.isdir()):
                raise ValueError(f'Unsafe archive member: {member.name}')
            if member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as reader, path.open('wb') as writer:
                    shutil.copyfileobj(reader, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', choices=['weights', 'tests', 'references'], default=['weights', 'tests', 'references'])
    parser.add_argument('--cache', type=Path, default=ROOT / '.cache/assets')
    parser.add_argument('--verify-only', action='store_true', help='Verify cached archives/weights without network access.')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for asset in json.loads((ROOT / 'assets.json').read_text())['assets']:
        if asset['group'] not in args.groups:
            continue
        path = args.cache / asset['name'] if asset['archive'] else ROOT / asset['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(path)
            print(f'Downloading {asset["name"]} ({asset["bytes"] / 2**20:.1f} MiB)', flush=True)
            partial = path.with_suffix(path.suffix + '.partial')
            request = urllib.request.Request(asset['url'], headers={'User-Agent': 'DG-PFT/1.0'})
            with urllib.request.urlopen(request, timeout=120) as reader, partial.open('wb') as writer:
                shutil.copyfileobj(reader, writer)
            if partial.stat().st_size != asset['bytes'] or digest(partial) != asset['sha256']:
                raise ValueError(f'Incomplete or corrupted download: {partial}')
            partial.replace(path)
        if path.stat().st_size != asset['bytes'] or digest(path) != asset['sha256']:
            raise ValueError(f'Checksum mismatch: {path}')
        print(f'Verified {asset["name"]}', flush=True)
        if asset['archive'] and not args.verify_only:
            safe_extract(path, ROOT)


if __name__ == '__main__':
    main()
