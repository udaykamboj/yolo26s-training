"""Package the existing HBB source for separate hosting; never write into data/."""
import json
import zipfile
from pathlib import Path

from portability.config import ROOT, paths, read_config, write_json
from portability.downloads import digest


def main():
    config = read_config()
    source = ROOT / 'data'
    if not source.is_dir():
        raise SystemExit(f'Original dataset is not available: {source}')
    p = paths(config)
    output = p['processed'] / 'distribution' / 'fuel-hbb-source.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in source.rglob('*') if f.is_file())
    if any(f.is_symlink() for f in source.rglob('*')):
        raise SystemExit('Source symlinks must be reviewed before distribution')
    before = {f.relative_to(source).as_posix(): digest(f) for f in files}
    marker = output.with_suffix('.json')
    if output.is_file() and marker.is_file():
        previous = json.loads(marker.read_text(encoding='utf-8'))
        if previous.get('source_files') == before and previous.get('sha256') == digest(output):
            print(f'Reusing verified archive: {output}')
            return
    partial = output.with_suffix('.zip.part')
    # PNG/JPEG files are already compressed. Store them without wasting CPU recompressing.
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, file in enumerate(files, 1):
            z.write(file, Path('data') / file.relative_to(source))
            if i % 500 == 0:
                print(f'Packaged {i}/{len(files)} files', flush=True)
    after = {f.relative_to(source).as_posix(): digest(f) for f in files}
    if before != after:
        partial.unlink(missing_ok=True)
        raise SystemExit('Source changed during packaging; retry after dataset updates finish')
    partial.replace(output)
    metadata = {'sha256': digest(output), 'size': output.stat().st_size, 'source_files': before}
    write_json(marker, metadata)
    print(f'Archive: {output}\nSHA256: {metadata["sha256"]}\nBytes: {metadata["size"]}')
    print('Host this archive outside GitHub, then set dataset.download.url, sha256 and size in portable.config.json.')


if __name__ == '__main__':
    main()
