"""Inventory devices; select only backends the application can actually exercise."""
import csv
import io
import json
import os
import platform
import re
import shutil
import subprocess
from .network import urlopen, network_error


def cuda_driver_version(summary):
    """NVIDIA-SMI may label this CUDA Version or CUDA UMD Version."""
    match = re.search(r'CUDA\s+(?:UMD\s+)?Version\s*:\s*([\d.]+)', summary, re.I)
    return match.group(1) if match else None


def command(args, timeout=30):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def inventory():
    info = {'os': platform.platform(), 'architecture': platform.machine(),
            'python': platform.python_version(), 'cpus': os.cpu_count(), 'display_adapters': [], 'nvidia': []}
    if os.name == 'nt':
        ps = command(['powershell.exe', '-NoProfile', '-Command',
                      'Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID,AdapterRAM,DriverVersion | ConvertTo-Json -Compress'])
        if ps.returncode == 0 and ps.stdout.strip():
            devices = json.loads(ps.stdout)
            info['display_adapters'] = devices if isinstance(devices, list) else [devices]
    smi = shutil.which('nvidia-smi')
    if not smi and os.name == 'nt':
        from pathlib import Path
        system_root = os.environ.get('SystemRoot')
        candidate = Path(system_root) / 'System32' / 'nvidia-smi.exe' if system_root else None
        if candidate and candidate.is_file():
            smi = str(candidate)
    if smi:
        try:
            result = command([smi, '--query-gpu=index,uuid,name,memory.total,memory.free,driver_version,compute_cap', '--format=csv,noheader,nounits'])
            if result.returncode == 0:
                fields = ('index', 'uuid', 'name', 'vram_mib', 'free_mib', 'driver', 'compute_capability')
                info['nvidia'] = [dict(zip(fields, [v.strip() for v in row])) for row in csv.reader(io.StringIO(result.stdout))]
            summary = command([smi])
            version = cuda_driver_version(summary.stdout)
            if version:
                info['driver_cuda_max'] = version
            else:
                info['nvidia_error'] = 'NVIDIA-SMI did not report a CUDA driver API version'
        except (OSError, subprocess.TimeoutExpired) as exc:
            info['nvidia_error'] = str(exc)
    return info


def select_channel(info, torch_version, cache):
    from .config import write_json
    if not info.get('nvidia') or not info.get('driver_cuda_max'):
        return 'cpu'
    cached = cache / 'cuda-channels.json'
    try:
        with urlopen('https://download.pytorch.org/whl/', timeout=30) as response:
            channels = set(re.findall(r'href=[\"\'](?:[^\"\']*/)?(cu\d+)/[\"\']', response.read().decode()))
        write_json(cached, sorted(channels))
    except Exception as exc:
        if not cached.exists():
            raise RuntimeError('NVIDIA GPU detected, but CUDA wheel discovery could not connect to the official index: '
                               f'{network_error(exc)}. Retry startup. This is not a GPU incompatibility.') from exc
        print(f'CUDA index unavailable; using cached official channels: {network_error(exc)}', flush=True)
        channels = json.loads(cached.read_text(encoding='utf-8'))
    major, minor = map(int, info['driver_cuda_max'].split('.')[:2])
    maximum = major * 10 + minor
    unverified = []
    for channel in sorted(channels, key=lambda s: int(s[2:]), reverse=True):
        if int(channel[2:]) > maximum:
            continue
        marker = cache / f'{channel}-torch-{torch_version}-windows.json'
        try:
            with urlopen(f'https://download.pytorch.org/whl/{channel}/torch/', timeout=30) as response:
                html = response.read().decode()
            # Exact pinned release, Python ABI, OS and architecture must all match.
            pattern = rf'torch-{re.escape(torch_version)}(?:%2B|\+){channel}-cp312-cp312-win_amd64\.whl'
            supported = re.search(pattern, html, re.I) is not None
            write_json(marker, {'supported': supported})
        except Exception as exc:
            supported = json.loads(marker.read_text(encoding='utf-8'))['supported'] if marker.exists() else False
            if not marker.exists():
                unverified.append(f'{channel}: {network_error(exc)}')
        if supported:
            return channel
    if unverified:
        raise RuntimeError('CUDA wheels could not be verified due to network errors; CPU was not selected as a hardware diagnosis. '
                           'Retry startup. ' + '; '.join(unverified[:3]))
    print('No compatible official CUDA wheel index found; selecting CPU.', flush=True)
    return 'cpu'


def probe():
    """Exercise CPU and every CUDA device with forward/backward, convolution and NMS."""
    import torch
    import torchvision
    devices, failures = [], []
    for device in ['cpu'] + [f'cuda:{i}' for i in range(torch.cuda.device_count())]:
        try:
            with torch.enable_grad():
                layer = torch.nn.Conv2d(3, 4, 3).to(device)
                x = torch.randn(1, 3, 16, 16, device=device, requires_grad=True)
                y = layer(x).square().mean()
                y.backward()
                if not torch.isfinite(y).item():
                    raise RuntimeError('nonfinite compute result')
                torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), 0.5)
            entry = {'device': device}
            if device != 'cpu':
                torch.cuda.synchronize(device)
                props = torch.cuda.get_device_properties(device)
                entry.update(name=props.name, vram=props.total_memory,
                             capability=list(torch.cuda.get_device_capability(device)),
                             free=torch.cuda.mem_get_info(device)[0])
            devices.append(entry)
        except Exception as exc:
            failures.append({'device': device, 'error': str(exc)})
    return {'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'cuda_runtime': torch.version.cuda, 'rocm': torch.version.hip,
            'devices': devices, 'failures': failures}


def choose_device(result, requested=None):
    usable = [d for d in result['devices'] if d['device'] != 'cpu']
    if requested and requested not in ('auto',):
        requested = f'cuda:{requested}' if requested.isdigit() else requested
        if requested not in [d['device'] for d in result['devices']]:
            raise ValueError(f'Requested device {requested} failed validation; usable devices: {result["devices"]}')
        return requested.removeprefix('cuda:')
    return max(usable, key=lambda d: d.get('free', 0))['device'].removeprefix('cuda:') if usable else 'cpu'
