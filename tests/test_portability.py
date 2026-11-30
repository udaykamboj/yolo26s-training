import copy
import hashlib
import importlib.util
import io
import json
import ssl
import tempfile
import unittest
import urllib.error
import zipfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from portability import datasets, downloads, hardware, models, environment, network
from portability.config import read_config, paths


HAS_DATA_LIBRARIES = bool(importlib.util.find_spec('PIL') and importlib.util.find_spec('yaml'))


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='portable test & unicode-é ')
        self.root = Path(self.temp.name).resolve()
        self.config = copy.deepcopy(read_config())
        self.config['paths'] = {key: str(self.root / value) for key, value in self.config['paths'].items()}
        self.root_patch = patch('portability.config.ROOT', self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_writable_paths_cannot_enter_source(self):
        self.config['paths']['processed'] = str(self.root / 'data' / 'generated')
        with self.assertRaises(ValueError):
            paths(self.config)

    def test_hbb_finite_values_and_classes(self):
        label = self.root / 'image.txt'
        for content in ('0 .5 .5 .1 .2', ''):
            label.write_text(content)
            datasets.validate_label(label, 1)
        for content in ('0 nan .5 .1 .2', '1 .5 .5 .1 .2', '0 .5 .5 -1 .2', '0 .1 .2 .3', '0.5 .1 .2 .3 .4'):
            label.write_text(content)
            with self.assertRaises(ValueError, msg=content):
                datasets.validate_label(label, 1)

    def test_split_stability_and_duplicate_grouping(self):
        source = self.root / 'data'
        images = [source / f'camera{i}' / f'photo{i}.jpg' for i in range(40)]
        images += [source / 'copy' / 'duplicate.jpg']
        entries = [(image, image.with_suffix('.txt'), None) for image in images]
        hashes = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(40)] + [hashlib.sha256(b'0').hexdigest()]
        result, _ = datasets.assign_splits(entries, hashes, source, self.config['dataset'])
        self.assertEqual(result[0][2], result[-1][2])
        self.assertEqual({'train', 'val', 'test'}, {e[2] for e in result})
        self.assertEqual(result, datasets.assign_splits(entries, hashes, source, self.config['dataset'])[0])
        # Changing the absolute project directory must not change split membership.
        moved = self.root / 'other drive' / 'data'
        moved_entries = [(moved / i.relative_to(source), moved / l.relative_to(source), s) for i, l, s in entries]
        moved_result, _ = datasets.assign_splits(moved_entries, hashes, moved, self.config['dataset'])
        self.assertEqual([e[2] for e in result], [e[2] for e in moved_result])

    def test_sequence_frames_stay_together(self):
        source = self.root / 'data'
        self.assertEqual(datasets.group_key(source / 'synthetic/images/frame_0053.png', source),
                         datasets.group_key(source / 'synthetic/images/frame_0083.png', source))
        self.assertEqual(datasets.group_key(source / 'camera/abcdefghijklmnopqrst_IMG_9561_MOV-0450.jpg', source),
                         datasets.group_key(source / 'camera/zyxwvutsrqponmlkjihg_IMG_9561_MOV-0451.jpg', source))

    def test_zip_traversal_rejected(self):
        archive = self.root / 'unsafe.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('../outside.txt', 'no')
        with self.assertRaises(ValueError):
            datasets.extract_archive(archive, self.config)
        self.assertFalse((self.root / 'outside.txt').exists())

    def test_explicit_missing_dataset_never_substituted(self):
        with self.assertRaisesRegex(ValueError, 'No substitute'):
            datasets.find_source(self.config, self.root / 'absent')

    def test_explicit_missing_model_never_substituted(self):
        with self.assertRaisesRegex(ValueError, 'No other model'):
            models.resolve_model(self.config, str(self.root / 'absent.pt'))

    def test_checksum_resume_and_cache(self):
        content = b'official verified weights'
        expected = hashlib.sha256(content).hexdigest()
        target = self.root / 'weights.pt'
        target.with_suffix('.pt.part').write_bytes(content[:8])
        class Response(io.BytesIO):
            status = 206
            headers = {'Content-Range': f'bytes 8-{len(content)-1}/{len(content)}'}
        with patch('urllib.request.urlopen', return_value=Response(content[8:])) as fetch:
            downloads.download('https://example.test/model', target, expected, len(content))
            self.assertEqual(target.read_bytes(), content)
            self.assertEqual(fetch.call_count, 1)
        with patch('urllib.request.urlopen', side_effect=AssertionError('must not download cached data')):
            downloads.download('https://example.test/model', target, expected, len(content))

    def test_corrupt_download_is_not_installed(self):
        class Response(io.BytesIO):
            status = 200
            headers = {}
        target = self.root / 'invalid.pt'
        with patch('urllib.request.urlopen', return_value=Response(b'wrong')):
            with self.assertRaises(RuntimeError):
                downloads.download('https://example.test/model', target, '0' * 64, retries=1)
        self.assertFalse(target.exists())

    def test_verified_complete_partial_reused_offline(self):
        content = b'finished before the previous process was interrupted'
        target = self.root / 'complete.pt'
        target.with_suffix('.pt.part').write_bytes(content)
        with patch('urllib.request.urlopen', side_effect=AssertionError('must reuse complete partial')):
            downloads.download('https://example.test/model', target, hashlib.sha256(content).hexdigest(), len(content))
        self.assertEqual(target.read_bytes(), content)

    def test_training_receives_selected_gpu_and_portable_paths(self):
        from train import run
        model = unittest.mock.Mock()
        fake = SimpleNamespace(YOLO=unittest.mock.Mock(return_value=model))
        args = SimpleNamespace(mode='train', workers=None, epochs=2, imgsz=64, batch=4, smoke_train=False)
        with patch.dict('sys.modules', {'ultralytics': fake}):
            run(args, self.config, self.root / 'dataset.yaml', self.root / 'model.pt', '5')
        options = model.train.call_args.kwargs
        self.assertEqual(options['device'], '5')
        self.assertEqual(options['data'], str(self.root / 'dataset.yaml'))
        self.assertTrue(str(options['project']).startswith(str(self.root)))
        self.assertFalse(options['amp'])

    def test_cpu_selection_and_device_validation(self):
        result = {'devices': [{'device': 'cpu'}, {'device': 'cuda:2', 'free': 1}, {'device': 'cuda:5', 'free': 5}]}
        self.assertEqual(hardware.choose_device(result), '5')
        self.assertEqual(hardware.choose_device(result, 'cpu'), 'cpu')
        self.assertEqual(hardware.choose_device({'devices': [{'device': 'cpu'}]}), 'cpu')
        with self.assertRaises(ValueError):
            hardware.choose_device(result, '0')

    def test_backend_discovery_respects_driver_and_wheel_abi(self):
        class Response(io.BytesIO):
            pass
        info = {'nvidia': [{'index': '4'}], 'driver_cuda_max': '12.8'}
        responses = [Response(b'<a href="cu126/">x</a><a href="cu130/">x</a>'),
                     Response(b'torch-2.6.0%2Bcu126-cp312-cp312-win_amd64.whl')]
        with patch('urllib.request.urlopen', side_effect=responses):
            self.assertEqual(hardware.select_channel(info, '2.6.0', self.root), 'cu126')
        self.assertEqual(hardware.select_channel({}, '2.6.0', self.root), 'cpu')

    def test_legacy_and_umd_cuda_driver_version_labels(self):
        self.assertEqual(hardware.cuda_driver_version('CUDA Version: 12.9'), '12.9')
        self.assertEqual(hardware.cuda_driver_version('KMD Version: 610.88 CUDA UMD Version: 13.3'), '13.3')
        self.assertIsNone(hardware.cuda_driver_version('CUDA Version: N/A'))

    def test_inventory_handles_umd_driver_output(self):
        def run(args, timeout=30):
            if args[0] == 'powershell.exe':
                return SimpleNamespace(returncode=0, stdout='[{"Name":"NVIDIA adapter"}]', stderr='')
            if any('--query-gpu=' in arg for arg in args):
                return SimpleNamespace(returncode=0, stdout='0, GPU-test, NVIDIA adapter, 12282, 9000, 610.88, 8.9\n', stderr='')
            return SimpleNamespace(returncode=0, stdout='NVIDIA-SMI 610.88 KMD Version: 610.88 CUDA UMD Version: 13.3', stderr='')
        with patch('portability.hardware.shutil.which', return_value='nvidia-smi'), patch('portability.hardware.command', side_effect=run):
            result = hardware.inventory()
        self.assertEqual(result['driver_cuda_max'], '13.3')
        self.assertEqual(len(result['nvidia']), 1)

    def test_tls_keeps_certificate_and_hostname_verification(self):
        context = network.tls_context()
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertGreaterEqual(context.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_certificate_failure_does_not_misdiagnose_gpu_as_cpu(self):
        error = urllib.error.URLError(ssl.SSLCertVerificationError('CERTIFICATE_VERIFY_FAILED'))
        info = {'nvidia': [{'index': '0'}], 'driver_cuda_max': '13.3'}
        with patch('urllib.request.urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'not a GPU incompatibility'):
                hardware.select_channel(info, '2.6.0', self.root)

    def test_cached_cuda_evidence_can_be_reused_offline(self):
        (self.root / 'cuda-channels.json').write_text(json.dumps(['cu126']))
        (self.root / 'cu126-torch-2.6.0-windows.json').write_text('{"supported":true}')
        info = {'nvidia': [{'index': '0'}], 'driver_cuda_max': '13.3'}
        with patch('urllib.request.urlopen', side_effect=OSError('offline')):
            self.assertEqual(hardware.select_channel(info, '2.6.0', self.root), 'cu126')

    def test_environment_reuses_and_rebuilds_after_move(self):
        (self.root / 'requirements.txt').write_text('torch==2.6.0\n')
        builder = unittest.mock.Mock()
        def create(folder):
            python = folder / 'Scripts' / 'python.exe'
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b'fixture executable; never run')
        builder.create.side_effect = create
        with patch('portability.environment.ROOT', self.root), \
             patch('portability.environment.venv.EnvBuilder', return_value=builder) as factory, \
             patch('portability.environment.environment_ok', return_value=True), \
             patch('portability.environment.execute') as execute:
            python = environment.ensure(self.config, 'cpu')
            self.assertTrue(python.exists())
            factory.assert_called_with(with_pip=True, clear=True)
            first_count = builder.create.call_count
            environment.ensure(self.config, 'cpu')
            self.assertEqual(builder.create.call_count, first_count)
            stamp = python.parent.parent / 'portable-environment.json'
            identity = json.loads(stamp.read_text(encoding='utf-8'))
            identity['root'] = 'old-machine-project'
            stamp.write_text(json.dumps(identity), encoding='utf-8')
            environment.ensure(self.config, 'cpu')
            self.assertEqual(builder.create.call_count, first_count + 1)

    @unittest.skipUnless(HAS_DATA_LIBRARIES, 'requires managed environment Pillow and PyYAML')
    def test_dataset_staging_reuse_and_readonly_originals(self):
        from PIL import Image
        source = self.root / 'data'
        source.mkdir()
        (source / 'classes.txt').write_text('fuel\n')
        for i in range(12):
            image = source / f'independent_{i}' / f'photo{i}{".jpg" if i == 0 else ".png"}'
            image.parent.mkdir()
            Image.new('RGB', (16, 16), (i, 50, 100)).save(image)
            if i == 0:
                image.write_bytes(image.read_bytes() + b'trailing bytes after JPEG end marker')
                image.with_suffix('.txt').write_bytes(b'\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n')
            else:
                image.with_suffix('.txt').write_text('0 0.5 0.5 0.2 0.2\n')
        before = {str(p.relative_to(source)): downloads.digest(p) for p in source.rglob('*') if p.is_file()}
        with patch('portability.datasets.ROOT', self.root):
            with self.assertRaisesRegex(ValueError, 'incomplete or changed'):
                datasets.prepare(self.config)
            yaml, report = datasets.prepare(self.config, str(source))
            self.assertTrue(yaml.is_file())
            self.assertEqual(report['images'], 12)
            self.assertEqual(report['files_copied_this_run'], 24)
            self.assertEqual(report['boxes'], 13)
            self.assertEqual(report['training_boxes'], 12)
            self.assertEqual(report['duplicate_rows_removed_from_copies'], 1)
            self.assertEqual(report['jpeg_copies_repaired'], 1)
            _, reused = datasets.prepare(self.config, str(source))
            self.assertEqual(reused['files_copied_this_run'], 0)
        after = {str(p.relative_to(source)): downloads.digest(p) for p in source.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    @unittest.skipUnless(HAS_DATA_LIBRARIES, 'requires managed environment Pillow and PyYAML')
    def test_yaml_manifest_and_splits_preserved_after_relocation(self):
        import yaml
        root = self.root / 'dataset'
        root.mkdir()
        for split in ('train', 'val', 'test'):
            image = root / 'images' / split / 'image.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'not needed for resolution test')
            label = root / 'labels' / split / 'image.txt'
            label.parent.mkdir(parents=True)
            label.write_text('')
        (root / 'train.txt').write_text('./images/train/image.png\n')
        data = root / 'data.yaml'
        data.write_text(yaml.safe_dump({'path': 'Z:/no-longer-present', 'train': 'train.txt',
                                        'val': 'images/val', 'test': 'images/test', 'names': ['fuel'],
                                        'download': 'this must never run'}))
        names, entries, _ = datasets.yaml_entries(data)
        self.assertEqual(names, ['fuel'])
        self.assertEqual([e[2] for e in entries], ['train', 'val', 'test'])
        self.assertTrue(all(e[0].is_file() and e[1].is_file() for e in entries))


if __name__ == '__main__':
    unittest.main()
