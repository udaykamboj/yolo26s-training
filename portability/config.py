"""One source of truth for portable paths and policy."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / 'portable.config.json'


def read_config():
    config = json.loads(CONFIG_FILE.read_text(encoding='utf-8-sig'))
    required = {'paths', 'dependencies', 'dataset', 'model', 'training'}
    if not required <= config.keys():
        raise ValueError(f'{CONFIG_FILE.name} must contain {sorted(required)}')
    return config


def resolve(value, base=ROOT):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def paths(config):
    result = {name: resolve(value) for name, value in config['paths'].items()}
    source = ROOT / 'data'
    for name in ('processed', 'cache', 'runtime', 'models', 'runs'):
        p = result[name]
        if p == source or source in p.parents or p == ROOT or ROOT not in p.parents:
            raise ValueError(f'Writable path {name} must be inside the project and outside data/: {p}')
        p.mkdir(parents=True, exist_ok=True)
    return result


def configure_process(config):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    for key in ('PYTHONHOME', 'PYTHONPATH', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS',
                'PIP_TRUSTED_HOST', 'PIP_NO_INDEX', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        os.environ.pop(key, None)
    p = paths(config)
    settings = {
        'YOLO_CONFIG_DIR': p['runtime'] / 'ultralytics',
        'TORCH_HOME': p['cache'] / 'torch',
        'MPLCONFIGDIR': p['runtime'] / 'matplotlib',
        'PIP_CACHE_DIR': p['cache'] / 'pip',
        'TEMP': p['runtime'] / 'temp',
        'TMP': p['runtime'] / 'temp',
    }
    for key, value in settings.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(value)
    os.environ['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
    os.environ['PIP_CONFIG_FILE'] = os.devnull
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['PYTHONUTF8'] = '1'
    os.chdir(ROOT)
    return p


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)
