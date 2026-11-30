"""Read-only HBB discovery and validation; all derived data lives in processed Data."""
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .config import ROOT, paths, resolve, write_json
from .downloads import digest

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def image_label(image):
    parts = list(image.parts)
    # Ultralytics maps the final images component to labels.
    if 'images' in parts:
        parts[len(parts) - 1 - parts[::-1].index('images')] = 'labels'
        standard = Path(*parts).with_suffix('.txt')
        if standard.is_file():
            return standard
    return image.with_suffix('.txt')


def class_names(value):
    if isinstance(value, dict):
        keys = sorted(int(k) for k in value)
        if keys != list(range(len(keys))):
            raise ValueError('Class IDs must be consecutive, starting at zero')
        value = [value[k] if k in value else value[str(k)] for k in keys]
    if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError('Dataset must define nonempty class names')
    if len(set(value)) != len(value):
        raise ValueError('Duplicate class names are ambiguous')
    return value


def load_yaml(path):
    import yaml
    value = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a YAML mapping')
    return value


def yaml_entries(path):
    """Resolve YAML directory/list/text-file splits without executing download fields."""
    config = load_yaml(path)
    names = class_names(config.get('names'))
    if 'nc' in config and int(config['nc']) != len(names):
        raise ValueError(f'{path}: nc differs from names')
    stated = Path(str(config.get('path', '.')))
    bases = [resolve(stated, path.parent), path.parent.resolve()]
    candidates = []
    for base in dict.fromkeys(bases):
        entries = []
        try:
            for split in ('train', 'val', 'test'):
                value = config.get(split)
                if not value:
                    if split != 'test':
                        raise ValueError(f'Missing required {split} split')
                    continue
                refs = value if isinstance(value, list) else [value]
                split_images = []
                for ref in refs:
                    location = resolve(ref, base)
                    if location.is_dir():
                        split_images.extend(sorted(p for p in location.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES))
                    elif location.is_file() and location.suffix.lower() == '.txt':
                        for line in location.read_text(encoding='utf-8-sig').splitlines():
                            if not line.strip():
                                continue
                            # Ultralytics manifests convention: ./ is relative to the manifest;
                            # other relative paths are anchored to the YAML dataset root.
                            image = resolve(line.strip(), location.parent if line.startswith('./') else base)
                            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                                raise ValueError(f'Manifest image missing: {image}')
                            split_images.append(image)
                    else:
                        raise ValueError(f'Split path does not exist: {location}')
                if not split_images:
                    raise ValueError(f'{path}: {split} is empty')
                entries.extend((image.resolve(), image_label(image.resolve()), split) for image in split_images)
            candidates.append(entries)
        except ValueError as exc:
            last_error = exc
    if not candidates:
        raise ValueError(f'Cannot resolve {path}. {last_error}. Use a relocated copy with valid split paths; originals were not changed.')
    if len(candidates) > 1 and candidates[0] != candidates[1]:
        raise ValueError(f'{path}: multiple valid YAML path interpretations; specify an unambiguous path')
    return names, candidates[0], 'preserved original YAML split membership'


def directory_entries(source, expected):
    yamls = sorted(list(source.rglob('*.yaml')) + list(source.rglob('*.yml')))
    if yamls:
        matches = []
        errors = []
        for path in yamls:
            try:
                names, entries, note = yaml_entries(path)
                if names == expected:
                    matches.append((path, names, entries, note))
            except (ValueError, OSError) as exc:
                errors.append(f'{path}: {exc}')
        if len(matches) != 1:
            raise ValueError(f'Expected one matching dataset YAML in {source}; found {len(matches)}. '
                             f'Select --data explicitly. Candidates: {[str(m[0]) for m in matches]}. Errors: {errors[:5]}')
        _, names, entries, note = matches[0]
        return names, entries, note
    classes = source / 'classes.txt'
    if not classes.is_file():
        archives = list(source.rglob('*.zip'))
        if archives:
            raise ValueError(f'{source}: only archived datasets are available. Select one with --data archive.zip: {archives[:5]}')
        raise ValueError(f'{source}: no dataset YAML or classes.txt; cannot verify dataset identity')
    names = class_names([line.strip() for line in classes.read_text(encoding='utf-8-sig').splitlines() if line.strip()])
    images = sorted(p.resolve() for p in source.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f'No supported images in {source}')
    entries = []
    explicit = []
    for image in images:
        relative = image.relative_to(source.resolve())
        split_parts = [p for p in relative.parts[:-1] if p in ('train', 'val', 'valid', 'validation', 'test')]
        split = {'valid': 'val', 'validation': 'val'}.get(split_parts[-1], split_parts[-1]) if split_parts else None
        explicit.append(split)
        entries.append((image, image_label(image), split))
    if any(explicit) and not all(explicit):
        raise ValueError('Mixed split and unsplit images. Supply a YAML defining membership; no data was reassigned.')
    labels = {e[1] for e in entries}
    orphans = [p for p in source.rglob('*.txt') if p.name != 'classes.txt' and p.resolve() not in labels]
    if orphans:
        raise ValueError(f'{len(orphans)} unpaired labels/text files in flat dataset, e.g. {orphans[:3]}')
    return names, entries, 'preserved existing directory splits' if all(explicit) else 'generated splits: no existing splits or YAML were present'


def extract_archive(archive, config):
    destination = paths(config)['processed'] / 'archives' / digest(archive)
    marker = destination / '.complete.json'
    if marker.exists():
        return destination
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if sum(m.file_size for m in members) > config['dataset']['max_archive_bytes']:
            raise ValueError('Archive exceeds configured uncompressed size limit')
        for m in members:
            target = (destination / m.filename.replace('\\', '/')).resolve()
            if destination.resolve() not in target.parents and target != destination.resolve():
                raise ValueError(f'Unsafe archive entry: {m.filename}')
            if stat.S_ISLNK(m.external_attr >> 16):
                raise ValueError(f'Archive symlinks are not allowed: {m.filename}')
        destination.mkdir(parents=True, exist_ok=True)
        z.extractall(destination)
    write_json(marker, {'archive_sha256': digest(archive)})
    return destination


def bounded_candidates(roots, depth, limit):
    visited = set()
    count = 0
    excluded = {'.git', '.runtime', '.cache', 'node_modules', 'Windows', 'Program Files', 'Program Files (x86)', '$Recycle.Bin', 'System Volume Information', 'processed Data'}
    for root in roots:
        root = resolve(root)
        if not root.is_dir():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            current = Path(directory)
            dirs[:] = sorted(d for d in dirs if d not in excluded and not (current / d).is_symlink())
            if len(current.relative_to(root).parts) >= depth:
                dirs.clear()
            if current in visited:
                dirs.clear()
                continue
            visited.add(current)
            count += 1
            if count > limit:
                raise ValueError(f'External search reached {limit} directories. Use --data or dataset.external_roots to narrow discovery.')
            for name in files:
                p = current / name
                if p.suffix.lower() in {'.yaml', '.yml'} or name == 'classes.txt':
                    yield p


def find_source(config, requested=None):
    policy = config['dataset']
    explicit = requested or policy['source']
    if explicit:
        path = resolve(explicit)
        if not path.exists():
            raise ValueError(f'Explicit dataset not found: {path}. No substitute was selected. Use --data to locate it.')
        return path
    local = ROOT / 'data'
    if local.is_dir() and any(local.iterdir()):
        return local
    remote = policy.get('download') or {}
    if remote.get('url'):
        from .downloads import download
        if not isinstance(remote.get('sha256'), str) or len(remote['sha256']) != 64:
            raise ValueError('Dataset download requires the archive SHA256 in portable.config.json')
        archive = paths(config)['processed'] / 'downloads' / (remote['sha256'] + '.zip')
        download(remote['url'], archive, remote['sha256'], remote.get('size'))
        return extract_archive(archive, config)
    roots = [resolve(v) for v in policy['external_roots']]
    roots += [ROOT.parent, Path.home() / 'Desktop', Path.home() / 'Documents', Path.home() / 'Downloads']
    if os.name == 'nt':
        # Search bounded drive roots only after local data is absent; never recursively scan system folders.
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        roots += [Path(f'{chr(65+i)}:/') for i in range(26) if mask & (1 << i)]
    matches = []
    for p in bounded_candidates(roots, policy['search_depth'], policy['search_limit']):
        try:
            if p.name == 'classes.txt':
                names, entries, _ = directory_entries(p.parent, policy['expected_names'])
                candidate = p.parent
            else:
                names, entries, _ = yaml_entries(p)
                candidate = p
            if names == policy['expected_names'] and entries:
                matches.append(candidate)
        except (ValueError, OSError):
            continue
    matches = list(dict.fromkeys(matches))
    # Class names alone do not prove identity: multiple unrelated datasets can be named fuel.
    # Relocated discovery must match the previously validated content, not just a folder name.
    previous = paths(config)['runtime'] / 'dataset.json'
    known_hashes = None
    if previous.is_file():
        known = json.loads(previous.read_text(encoding='utf-8'))
        manifest = paths(config)['processed'] / 'datasets' / known['identity'][:20] / 'manifest.json'
        if manifest.is_file():
            known_hashes = Counter((r['image_sha256'], r['label_sha256']) for r in json.loads(manifest.read_text(encoding='utf-8'))['files'])
    verified = []
    for candidate in matches:
        if known_hashes is None:
            continue
        try:
            _, entries, _ = yaml_entries(candidate) if candidate.is_file() else directory_entries(candidate, policy['expected_names'])
            content = Counter((digest(image), digest(label)) for image, label, _ in entries)
            if content == known_hashes:
                verified.append(candidate)
        except (ValueError, OSError):
            continue
    if known_hashes is None and policy.get('expected_content_sha256'):
        for candidate in matches:
            try:
                _, entries, _ = yaml_entries(candidate) if candidate.is_file() else directory_entries(candidate, policy['expected_names'])
                pairs = sorted((digest(image), digest(label)) for image, label, _ in entries)
                if hashlib.sha256(json.dumps(pairs).encode()).hexdigest() == policy['expected_content_sha256']:
                    verified.append(candidate)
            except (ValueError, OSError):
                continue
    matches = verified
    if len(matches) != 1:
        raise ValueError(f'Cannot uniquely locate the expected dataset by its validated content. Matches: {matches}. '
                         'Use --data PATH to identify the source on first use, or dataset.external_roots to narrow a relocated search. No unrelated data will be selected.')
    return matches[0]


def validate_label(path, classes):
    if not path.is_file():
        raise ValueError(f'Missing HBB annotation: {path}')
    count = 0
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = list(map(float, line.split()))
            if len(values) != 5 or not all(math.isfinite(v) for v in values):
                raise ValueError('expected five finite numbers')
            cls, x, y, w, h = values
            if cls != int(cls) or not 0 <= cls < classes or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError('invalid class ID or normalized HBB coordinates')
        except ValueError as exc:
            raise ValueError(f'{path}:{line_no}: {exc}') from exc
        count += 1
    return count


def compatible_label(path):
    """Retain first occurrences; YOLO compares rows at float32 precision."""
    raw = path.read_bytes()
    seen, lines, removed = set(), [], 0
    for line in raw.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        values = [float(v) for v in line.split()]
        key = struct.pack('5f', *(0.0 if v == 0 else v for v in values))
        if key in seen:
            removed += 1
        else:
            seen.add(key)
            lines.append(line)
    bom = raw.startswith(b'\xef\xbb\xbf')
    content = ('\n'.join(lines) + ('\n' if lines else '')).encode('utf-8') if removed or bom else raw
    return content, removed, bom


def group_key(image, source):
    relative = image.relative_to(source) if source in image.parents else image
    # Roboflow exports prepend randomized IDs. Remove those before grouping video frames.
    stem = re.sub(r'^[A-Za-z0-9]{20,}_', '', image.stem)
    stem = re.sub(r'(?:[-_]\d+|\(\d+\))$', '', stem)
    if re.fullmatch(r'frame_?\d+', image.stem, re.I):
        stem = 'frame-sequence'
    return str(relative.parent / stem)


def assign_splits(entries, hashes, source, policy):
    # Union frame groups and byte-identical images before assigning splits. Keep all files.
    parents = list(range(len(entries)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    keys = {}
    for i, (image, _, _) in enumerate(entries):
        for key in ('content:' + hashes[i], 'sequence:' + group_key(image, source)):
            if key in keys:
                parents[find(i)] = find(keys[key])
            keys[key] = i
    groups = defaultdict(list)
    for i in range(len(entries)):
        groups[find(i)].append(i)
    if len(groups) < 3:
        raise ValueError('Need at least three independent image/frame groups to create train/val/test splits. Supply explicit splits; no frame leakage was introduced.')
    train = policy['train_fraction']
    val = policy['val_fraction']
    if not (0 < train < 1 and 0 < val < 1 and train + val < 1):
        raise ValueError('Split fractions must leave nonempty train, val and test fractions')
    allocations = {}
    stable_groups = []
    for group in groups.values():
        stable = min(hashes[i] for i in group)
        n = int(hashlib.sha256(f'{policy["split_seed"]}:{stable}'.encode()).hexdigest(), 16) / 2**256
        split = 'train' if n < train else 'val' if n < train + val else 'test'
        stable_groups.append((stable, group))
        allocations[stable] = split
    # Very small fixtures may hash into fewer than three splits; choose entire groups deterministically.
    for split in ('train', 'val', 'test'):
        if split not in allocations.values():
            counts = Counter(allocations.values())
            stable, group = min((s, g) for s, g in stable_groups if counts[allocations[s]] > 1)
            allocations[stable] = split
    result = list(entries)
    for stable, group in stable_groups:
        for i in group:
            image, label, _ = entries[i]
            result[i] = image, label, allocations[stable]
    return result, len(groups)


def prepare(config, requested=None):
    from PIL import Image
    import yaml
    p = paths(config)
    source = find_source(config, requested)
    if source.is_dir() and not (source / 'classes.txt').exists():
        existing_images = any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in source.rglob('*'))
        existing_yaml = list(source.rglob('*.yaml')) + list(source.rglob('*.yml'))
        archives = list(source.rglob('*.zip'))
        if not existing_images and not existing_yaml and archives:
            if len(archives) != 1:
                raise ValueError(f'Multiple archives found. Select --data explicitly: {archives}')
            source = archives[0]
    if source.suffix.lower() == '.zip':
        source = extract_archive(source, config)
    if source.is_file():
        names, entries, split_note = yaml_entries(source)
        source_root = source.parent
    else:
        # An archive containing one dataset root is accepted without flattening its files.
        if not (source / 'classes.txt').exists() and not list(source.glob('*.yaml')) and not list(source.glob('*.yml')):
            children = [d for d in source.iterdir() if d.is_dir()]
            if len(children) == 1 and not any(f.suffix.lower() in IMAGE_SUFFIXES for f in source.iterdir()):
                source = children[0]
        names, entries, split_note = directory_entries(source, config['dataset']['expected_names'])
        source_root = source.resolve()
    if names != config['dataset']['expected_names']:
        raise ValueError(f'Dataset class mapping {names} differs from expected {config["dataset"]["expected_names"]}; no replacement or remapping was performed.')
    for classes_file in source_root.rglob('classes.txt'):
        sub_names = [line.strip() for line in classes_file.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if sub_names != names:
            raise ValueError(f'Conflicting class mapping in {classes_file}: {sub_names}; expected {names}')
    if len({e[0] for e in entries}) != len(entries):
        raise ValueError('An image is listed more than once or in multiple splits')
    if not requested and not config['dataset']['source'] and config['dataset'].get('expected_images') is not None:
        if len(entries) != config['dataset']['expected_images']:
            raise ValueError(f'Dataset is incomplete or changed: expected {config["dataset"]["expected_images"]} images, found {len(entries)}. '
                             'Check that the entire data/ folder was cloned. For an intentional replacement, use --data explicitly.')
    print(f'Validating {len(entries):,} images and HBB labels from {source} (read-only)...', flush=True)
    hashes, records, compatible_labels = [], [], []
    errors = []
    for index, (image, label, split) in enumerate(entries):
        try:
            count = validate_label(label, len(names))
            normalized_label, duplicate_rows, bom = compatible_label(label)
            with Image.open(image) as im:
                if min(im.size) < 10:
                    raise ValueError('Image dimension is smaller than 10 pixels')
                im.verify()
                is_jpeg = im.format in ('JPEG', 'JPG')
            needs_jpeg_repair = False
            if is_jpeg:
                with image.open('rb') as image_bytes:
                    image_bytes.seek(-2, 2)
                    needs_jpeg_repair = image_bytes.read() != b'\xff\xd9'
            image_hash, label_hash = digest(image), digest(label)
            relative = image.relative_to(source_root).as_posix() if source_root in image.parents else image.as_posix()
            hashes.append(image_hash)
            compatible_labels.append(normalized_label)
            records.append({'image': relative, 'image_sha256': image_hash, 'label_sha256': label_hash, 'boxes': count,
                            'training_boxes': count - duplicate_rows, 'duplicate_rows_removed': duplicate_rows,
                            'label_bom_removed': bom, 'jpeg_repaired': needs_jpeg_repair})
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        if (index + 1) % 500 == 0:
            print(f'  Validated {index + 1:,}/{len(entries):,}', flush=True)
    if errors:
        write_json(p['processed'] / 'validation-errors.json', {'source': str(source), 'errors': errors})
        raise ValueError(f'{len(errors)} invalid image/label pairs. See processed Data/validation-errors.json. Originals were left unchanged; no examples were silently dropped.')
    content_hash = hashlib.sha256(json.dumps(sorted((r['image_sha256'], r['label_sha256']) for r in records)).encode()).hexdigest()
    expected_content = config['dataset'].get('expected_content_sha256')
    if not requested and not config['dataset']['source'] and expected_content and expected_content != content_hash:
        raise ValueError('Dataset content differs from the expected release. Check the cloned data/ files; no alternate dataset was selected. '
                         'Use --data explicitly only for an intentional dataset replacement.')
    group_count = None
    if not any(e[2] for e in entries):
        entries, group_count = assign_splits(entries, hashes, source_root, config['dataset'])
    if not {'train', 'val'} <= {e[2] for e in entries}:
        raise ValueError('Dataset must contain nonempty train and val splits')
    seen_hashes = {}
    for i, (_, _, split) in enumerate(entries):
        records[i]['split'] = split
        if hashes[i] in seen_hashes and seen_hashes[hashes[i]] != split:
            raise ValueError('Identical images appear across existing splits. Supply a corrected copy; original splits were not modified.')
        seen_hashes[hashes[i]] = split
    # The source identity excludes derived compatibility metadata, avoiding duplicate datasets.
    identity_records = [{k: r[k] for k in ('image', 'image_sha256', 'label_sha256', 'boxes', 'split')} for r in records]
    identity = hashlib.sha256(json.dumps({'records': identity_records, 'names': names}, sort_keys=True).encode()).hexdigest()
    output = p['processed'] / 'datasets' / identity[:20]
    previous = {}
    previous_manifest = output / 'manifest.json'
    if previous_manifest.is_file():
        previous = {r['image']: r for r in json.loads(previous_manifest.read_text(encoding='utf-8'))['files']}
    manifests = defaultdict(list)
    copied = 0
    for i, (image, label, split) in enumerate(entries):
        # Source-relative hash preserves every pair, even when folder basenames collide.
        key = hashlib.sha256(records[i]['image'].encode()).hexdigest()[:20] + '_' + image.name
        image_out = output / 'images' / split / key
        label_out = output / 'labels' / split / Path(key).with_suffix('.txt')
        record = records[i]
        prior = previous.get(record['image'], {})
        for kind, original, target, expected in (('image', image, image_out, hashes[i]), ('label', label, label_out, record['label_sha256'])):
            target.parent.mkdir(parents=True, exist_ok=True)
            normalization = record['jpeg_repaired'] if kind == 'image' else (record['duplicate_rows_removed'] or record['label_bom_removed'])
            prior_valid = prior.get('compatibility_version') == 1 and prior.get('image_sha256') == record['image_sha256'] and prior.get('label_sha256') == record['label_sha256']
            processed_expected = prior.get(f'processed_{kind}_sha256') if prior_valid else (None if normalization else expected)
            current_digest = digest(target) if target.is_file() else None
            if not current_digest or not processed_expected or current_digest != processed_expected:
                temp = target.with_suffix(target.suffix + '.part')
                if kind == 'label' and normalization:
                    temp.write_bytes(compatible_labels[i])
                elif kind == 'image' and normalization:
                    from PIL import ImageOps
                    with Image.open(original) as im:
                        ImageOps.exif_transpose(im).save(temp, format='JPEG', subsampling=0, quality=100)
                else:
                    shutil.copyfile(original, temp)
                    if digest(temp) != expected:
                        raise ValueError(f'Source changed during copying: {original}; retry validation')
                current_digest = digest(temp)
                temp.replace(target)
                copied += 1
            record[f'processed_{kind}_sha256'] = current_digest
        record['compatibility_version'] = 1
        manifests[split].append(image_out)
    dataset_yaml = output / 'data.yaml'
    data = {'path': str(output), 'names': dict(enumerate(names))}
    for split in manifests:
        data[split] = f'images/{split}'
    dataset_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    report = {'source': str(source), 'dataset_sha256': identity, 'images': len(entries),
              'source_content_sha256': content_hash,
              'boxes': sum(r['boxes'] for r in records), 'classes': names,
              'training_boxes': sum(r['training_boxes'] for r in records),
              'duplicate_rows_removed_from_copies': sum(r['duplicate_rows_removed'] for r in records),
              'jpeg_copies_repaired': sum(r['jpeg_repaired'] for r in records),
              'splits': {s: len(v) for s, v in manifests.items()}, 'split_policy': split_note,
              'independent_groups': group_count, 'duplicate_images': len(hashes) - len(set(hashes)),
              'files_copied_this_run': copied, 'files': records}
    write_json(output / 'manifest.json', report)
    changes = [r for r in records if r['duplicate_rows_removed'] or r['label_bom_removed'] or r['jpeg_repaired']]
    write_json(output / 'compatibility.json', {'source_modified': False, 'files': changes,
               'note': 'Exact duplicate HBB rows and UTF-8 BOMs are removed only from copies to match YOLO parsing; JPEG repairs use the same Pillow operation as Ultralytics.'})
    write_json(p['runtime'] / 'dataset.json', {'source': str(source), 'yaml': str(dataset_yaml), 'identity': identity})
    if changes:
        print(f'Using documented compatibility adjustments in processed copies only: '
              f'{report["jpeg_copies_repaired"]} JPEG repairs, '
              f'{report["duplicate_rows_removed_from_copies"]} exact duplicate annotation rows removed. '
              f'See {output / "compatibility.json"}.', flush=True)
    print(f'Dataset ready: {report["splits"]}; {copied} files copied; originals unchanged.', flush=True)
    return dataset_yaml, report
