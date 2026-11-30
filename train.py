"""Train an Ultralytics YOLO26s detector on the prepared fuel dataset."""

import os


def run(args, config, data, weights, device):
    from ultralytics import YOLO
    from portability.config import paths, resolve
    p = paths(config)
    model = YOLO(str(weights), task='detect')
    if args.mode == 'predict':
        if not args.input:
            raise ValueError('--mode predict requires --input (image, video, or directory)')
        source = resolve(args.input)
        if not source.exists():
            raise ValueError(f'Prediction input does not exist: {source}')
        model.predict(source=str(source), device=device, imgsz=args.imgsz,
                      project=str(p['runs']), name='predict', save=True)
        return
    if args.mode == 'val':
        import yaml
        if args.split not in yaml.safe_load(data.read_text(encoding='utf-8')):
            raise ValueError(f'Dataset has no {args.split} split; no other split was selected')
        model.val(data=str(data), split=args.split, device=device, imgsz=args.imgsz,
                  project=str(p['runs']), name='validation', batch=1 if device == 'cpu' and args.batch < 1 else args.batch)
        return
    workers = args.workers if args.workers is not None else min(8, max(0, (os.cpu_count() or 2) // 2))
    options = dict(data=str(data), epochs=args.epochs, imgsz=args.imgsz,
                   batch=1 if device == 'cpu' and args.batch < 1 else args.batch,
                   workers=workers, device=device, project=str(p['runs']), name=config['training']['name'],
                   cache=False, plots=False)
    if args.smoke_train:
        options.update(epochs=1, imgsz=64, batch=2, workers=0, fraction=0.005,
                       val=False, save=False, amp=False, name='portable-smoke')
    # Disable AMP's separate reference-model download. The selected exact checkpoint
    # has already passed a real forward pass; full precision also supports older GPUs.
    options['amp'] = False
    model.train(**options)


def main():
    from portable import main as portable_main
    return portable_main()


if __name__ == "__main__":
    raise SystemExit(main())
