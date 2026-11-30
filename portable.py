"""Portable application entry point. Launch Start.cmd on Windows."""
import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from portability.config import ROOT, configure_process, read_config, write_json


def parse(argv=None):
    config = read_config()
    defaults = config['training']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Prepare and validate everything without starting a training run')
    parser.add_argument('--test', action='store_true', help='Run portable unit/integration tests without installing ML packages')
    parser.add_argument('--smoke-train', action='store_true', help='Run one small training epoch after validation')
    parser.add_argument('--prepare-only', action='store_true', help='Validate and stage the dataset without model downloads or training')
    parser.add_argument('--cpu', action='store_true', help='Select and verify CPU execution')
    parser.add_argument('--data', help='Explicit dataset YAML, HBB directory, or ZIP (never silently substituted)')
    parser.add_argument('--model', help='Exact local checkpoint path, or omit for official YOLO26s')
    parser.add_argument('--epochs', type=int, default=defaults['epochs'])
    parser.add_argument('--imgsz', type=int, default=defaults['imgsz'])
    parser.add_argument('--batch', type=int, default=defaults['batch'])
    parser.add_argument('--workers', type=int, default=defaults['workers'])
    parser.add_argument('--device', default=None, help='Verified GPU index or cpu; omit for automatic selection')
    parser.add_argument('--mode', choices=('train', 'val', 'predict'), default='train')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--input', help='Image/video/directory for prediction; resolved relative to project')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--channel', default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv), config


def worker(args, config, p):
    from portability.hardware import choose_device, probe
    from portability.datasets import prepare
    from portability.models import resolve_model
    import numpy as np
    import torch
    from ultralytics import YOLO, settings
    settings.update({'datasets_dir': str(p['processed']), 'weights_dir': str(p['models']),
                     'runs_dir': str(p['runs']), 'sync': False})
    result = probe()
    write_json(p['runtime'] / 'compute.json', result)
    device = choose_device(result, 'cpu' if args.cpu else args.device)
    selected = next((d for d in result['devices'] if d['device'] == ('cpu' if device == 'cpu' else f'cuda:{device}')), {})
    if device != 'cpu':
        print(f'Selected GPU: {selected.get("name", device)}; CUDA device {device}; '
              f'{selected.get("vram", 0) / 1024**3:.1f} GiB VRAM', flush=True)
    else:
        print('Selected CPU execution' + (' (explicit verification request).' if args.cpu else ' (GPU unavailable or incompatible).'), flush=True)
    if not result['devices'] or not any(d['device'] == 'cpu' for d in result['devices']):
        raise RuntimeError(f'CPU/native operator verification failed: {result}')
    if args.channel != 'cpu' and device == 'cpu' and not (args.cpu or args.device == 'cpu'):
        print('CUDA compute did not pass; requesting a verified CPU environment.', flush=True)
        return 75
    data, report = prepare(config, args.data)
    if args.prepare_only:
        return 0
    weights = resolve_model(config, args.model)
    print(f'Loading {weights.name}; selected device: {device}', flush=True)
    try:
        model = YOLO(str(weights), task='detect')
        if model.task != 'detect':
            raise ValueError(f'Requested model task is {model.task}; expected HBB detection')
        # Exercise the actual YOLO model before starting a long run.
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), imgsz=64, device=device, verbose=False, save=False)
    except Exception:
        if device != 'cpu' and not args.device:
            print('YOLO GPU inference failed; retrying the exact same model on CPU.', flush=True)
            traceback.print_exc()
            return 75
        raise
    # Exercise an actual dataset batch without running an optimizer or a training epoch.
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    dataset_info = check_det_dataset(str(data), autodownload=False)
    cfg = get_cfg(overrides={'imgsz': 64, 'batch': 1, 'workers': 0, 'cache': False,
                             'fraction': 1.0, 'task': 'detect'})
    reader_report = {}
    for split, expected_count in report['splits'].items():
        dataset = build_yolo_dataset(cfg, dataset_info[split], batch=1, data=dataset_info, mode='val')
        if len(dataset) != expected_count:
            raise RuntimeError(f'YOLO rejected examples from {split}: expected {expected_count}, loaded {len(dataset)}. '
                               'Inspect the processed-copy validation log; no source files were modified.')
        sample = dataset[0]
        if sample['img'].numel() == 0:
            raise RuntimeError(f'YOLO dataset reader returned an empty {split} image')
        reader_report[split] = {'images': len(dataset), 'boxes': sum(len(label['cls']) for label in dataset.labels)}
    if sum(v['boxes'] for v in reader_report.values()) != report['training_boxes']:
        raise RuntimeError('YOLO annotation counts differ from the original HBB rows (for example duplicate boxes). '
                           'Review the processed copies before training; no annotations were silently discarded.')
    write_json(data.parent / 'ultralytics-validation.json', reader_report)
    write_json(p['runtime'] / 'resolved.json', {'project': str(ROOT), 'dataset': str(data),
               'model': str(weights), 'model_sha256': __import__('portability.downloads', fromlist=['digest']).digest(weights),
               'device': device, 'channel': args.channel, 'dataset_images': report['images'], 'splits': report['splits']})
    print(f'Environment, dataset batch loading and YOLO inference verified on {device}.', flush=True)
    if args.check:
        print('Setup check completed; no training was started.', flush=True)
        return 0
    from train import run
    run(args, config, data, weights, device)
    return 0


def main(argv=None):
    args, config = parse(argv)
    p = configure_process(config)
    from portability.network import configure_https
    configure_https()
    if args.test:
        import unittest
        suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.worker:
        return worker(args, config, p)
    from portability.locking import startup_lock
    with startup_lock(p['runtime'] / 'startup.lock'):
        return launch(args, config, p, argv)


def launch(args, config, p, argv):
    if os.name != 'nt' or sys.maxsize <= 2**32:
        raise RuntimeError('This managed runtime supports 64-bit Windows 10/11. Other platforms are not validated.')
    from portability.environment import ensure
    from portability.hardware import inventory, select_channel
    hardware = inventory()
    write_json(p['runtime'] / 'hardware.json', hardware)
    print('Detected hardware: ' + json.dumps(hardware, indent=2), flush=True)
    channel = 'cpu' if args.cpu or args.device == 'cpu' else select_channel(hardware, config['dependencies']['torch'], p['cache'])
    original = list(argv if argv is not None else sys.argv[1:])
    for backend in dict.fromkeys((channel, 'cpu')):
        try:
            python = ensure(config, backend)
        except Exception:
            if backend == 'cpu' or args.device and args.device != 'cpu':
                raise
            traceback.print_exc()
            print('Accelerated runtime unavailable; preparing CPU fallback.', flush=True)
            continue
        result = subprocess.run([str(python), str(ROOT / 'portable.py'), '--worker', '--channel', backend] + original)
        if result.returncode == 75 and backend != 'cpu':
            continue
        return result.returncode
    raise RuntimeError('No usable compute backend passed validation')


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        p = configure_process(read_config())
        log = p['runtime'] / 'logs' / 'startup-error.txt'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(traceback.format_exc(), encoding='utf-8')
        print(f'ERROR: {exc}\nDiagnostic: {log}', file=sys.stderr, flush=True)
        raise SystemExit(1)
