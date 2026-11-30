"""Resolve exact model identities, never replace requested checkpoints."""
import re
import shutil
from pathlib import Path

from .config import ROOT, paths, resolve
from .downloads import digest, download


def resolve_model(config, requested=None):
    policy = config['model']
    expected = policy['name']
    p = paths(config)
    if requested and requested != expected:
        explicit = resolve(requested)
        if not explicit.is_file():
            raise ValueError(f'Requested model does not exist: {explicit}. No other model was selected.')
        # Explicit local checkpoints belong to the user; no implicit URL/code loading.
        return explicit
    if not re.fullmatch(r'[A-Za-z0-9_-]+\.pt', expected) or not re.fullmatch(r'v[\d.]+', policy['release']):
        raise ValueError('Official model name/release is invalid')
    target = p['models'] / expected
    candidates = [target, ROOT / expected, ROOT / 'weights' / expected]
    for folder in policy['external_roots']:
        base = resolve(folder)
        if base.is_dir():
            candidates.extend(base.rglob(expected))
    candidates.extend((ROOT / 'data').rglob(expected))
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            if digest(candidate) == policy['sha256']:
                if candidate != target:
                    shutil.copyfile(candidate, target)
                return target
            if candidate != target:
                raise ValueError(f'{candidate} has the expected name but a different checksum. '
                                 'Use --model with its explicit path if this is an intentional custom checkpoint.')
            print(f'{target.name} failed integrity verification; retrieving the exact official resource.', flush=True)
    url = f'https://github.com/ultralytics/assets/releases/download/{policy["release"]}/{expected}'
    return download(url, target, policy['sha256'], policy['size'])
