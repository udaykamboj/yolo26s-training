"""Isolated, repairable environments and reusable wheel caches."""
import hashlib
import json
import os
import subprocess
import sys
import venv
from pathlib import Path

from .config import ROOT, paths, write_json


def repair_native_runtime(config, log):
    """Use only Microsoft's signed redistributable; never request elevation ourselves."""
    if os.name != 'nt':
        return
    cache = paths(config)['cache']
    target = cache / 'vc_redist.x64.exe'
    # Structured environment variables avoid interpolating filesystem paths as PowerShell code.
    script = r'''
$ErrorActionPreference = 'Stop'
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$target = $env:PORTABLE_VC_INSTALLER
if (-not (Test-Path -LiteralPath $target)) {
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Invoke-WebRequest -UseBasicParsing 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile ($target + '.part')
  Move-Item -LiteralPath ($target + '.part') -Destination $target -Force
}
$sig = Get-AuthenticodeSignature -LiteralPath $target
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {
  throw 'Microsoft runtime signature verification failed. No installer was executed.'
}
$p = Start-Process -FilePath $target -ArgumentList '/install /quiet /norestart' -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode -notin 0,1638,3010) { throw "Native runtime installation failed (exit $($p.ExitCode)); Windows policy may require an administrator." }
'''
    env = dict(os.environ, PORTABLE_VC_INSTALLER=str(target))
    execute(['powershell.exe', '-NoProfile', '-Command', script], log, env=env)


def execute(args, log, env=None):
    print('Running: ' + ' '.join(str(v) for v in args), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as output:
        proc = subprocess.Popen([str(v) for v in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', env=env)
        for line in proc.stdout:
            print(line, end='', flush=True)
            output.write(line)
            output.flush()
        code = proc.wait()
    if code:
        raise RuntimeError(f'Command failed (exit {code}). Full log: {log}')


def expected_versions(config, channel):
    versions = dict(config['dependencies'])
    for package in ('torch', 'torchvision'):
        versions[package] += '+' + channel
    return versions


def environment_ok(python, config, channel):
    versions = expected_versions(config, channel)
    script = ('import importlib.metadata as m,json; '
              f'expected=json.loads({json.dumps(json.dumps(versions))}); '
              'assert all(m.version(k)==v for k,v in expected.items()), "Dependency profile changed"; '
              'from pip._vendor.packaging.requirements import Requirement as R; '
              f'specs=[R(s) for s in {repr((ROOT / "requirements.txt").read_text(encoding="utf-8-sig").splitlines())} if s.strip() and not s.lstrip().startswith("#")]; '
              'assert all((r.marker and not r.marker.evaluate()) or m.version(r.name) in r.specifier for r in specs), "Requirements changed or incompatible package installed"; '
              'import torch,torchvision,ultralytics,yaml,PIL,cv2; '
              'torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]),torch.ones(1),0.5)')
    try:
        result = subprocess.run([str(python), '-I', '-c', script], capture_output=True, text=True, timeout=120)
        if result.returncode:
            print('Environment requires preparation: ' + result.stderr[-1800:], flush=True)
            return False
        result = subprocess.run([str(python), '-m', 'pip', 'check'], capture_output=True, text=True, timeout=60)
        if result.returncode:
            print(result.stdout + result.stderr, flush=True)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure(config, channel):
    p = paths(config)
    requirement_text = (ROOT / 'requirements.txt').read_text(encoding='utf-8')
    profile = hashlib.sha256((requirement_text + json.dumps(config['dependencies'], sort_keys=True)).encode()).hexdigest()[:12]
    env_dir = p['runtime'] / 'envs' / f'py312-{channel}-{profile}'
    python = env_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    stamp = env_dir / 'portable-environment.json'
    identity = {'root': str(ROOT), 'base_python': str(Path(sys.executable).resolve()),
                'python': sys.version, 'profile': profile, 'channel': channel}
    same_location = False
    try:
        same_location = json.loads(stamp.read_text(encoding='utf-8')) == identity
    except (OSError, ValueError):
        pass
    log = p['runtime'] / 'logs' / f'install-{channel}.log'
    if same_location and python.is_file() and environment_ok(python, config, channel):
        print(f'Reusing verified {channel} environment.', flush=True)
        return python
    print(f'Preparing isolated {channel} environment. Moved virtual environments are rebuilt automatically.', flush=True)
    # Recreate incompatible environments so unrelated conflicting packages cannot survive.
    # venv only clears this fixed, validated project-local environment directory.
    if p['runtime'].resolve() not in env_dir.resolve().parents or env_dir.is_symlink():
        raise ValueError(f'Unsafe environment directory: {env_dir}')
    venv.EnvBuilder(with_pip=True, clear=True).create(env_dir)
    wheelhouse = p['cache'] / 'wheels' / f'py312-{channel}-{profile}'
    wheelhouse.mkdir(parents=True, exist_ok=True)
    constraints = wheelhouse / 'profile.txt'
    versions = expected_versions(config, channel)
    constraints.write_text('\n'.join(f'{k}=={v}' for k, v in versions.items()) + '\n', encoding='utf-8')
    complete = wheelhouse / 'complete.json'
    offline = complete.is_file()
    if not offline:
        # Fetch heavy accelerator packages exclusively from the official PyTorch index.
        execute([python, '-m', 'pip', 'download', '--only-binary=:all:', '--retries', '3', '--timeout', '90',
                 '--dest', wheelhouse, '--index-url', f'https://download.pytorch.org/whl/{channel}',
                 '-c', ROOT / 'requirements.txt',
                 f'torch=={versions["torch"]}', f'torchvision=={versions["torchvision"]}'], log)
        execute([python, '-m', 'pip', 'download', '--only-binary=:all:', '--retries', '3', '--timeout', '90',
                 '--dest', wheelhouse, '--index-url', 'https://pypi.org/simple', '--find-links', wheelhouse,
                 '-r', ROOT / 'requirements.txt', '-c', constraints], log)
        from .downloads import digest
        write_json(complete, {f.name: digest(f) for f in wheelhouse.glob('*.whl')})
    from .downloads import digest
    for filename, expected in json.loads(complete.read_text(encoding='utf-8')).items():
        wheel = wheelhouse / filename
        if not wheel.is_file() or digest(wheel) != expected:
            complete.unlink(missing_ok=True)
            raise RuntimeError(f'Cached dependency failed SHA256 validation: {wheel}. Retry startup to repair the cache.')
    execute([python, '-m', 'pip', 'install', '--no-index', '--find-links', wheelhouse, '--no-compile',
             '--only-binary=:all:', '--upgrade', '--force-reinstall',
             '-r', ROOT / 'requirements.txt', '-c', constraints], log)
    if not environment_ok(python, config, channel):
        print('Attempting repair with the official signed Microsoft C++ runtime...', flush=True)
        repair_native_runtime(config, log)
    if not environment_ok(python, config, channel):
        raise RuntimeError(f'{channel} environment failed import, native operator or dependency checks. See {log}. '
                           'Windows 10/11 and a working Windows runtime are required; driver/OS repairs cannot be performed by pip.')
    execute([python, '-m', 'pip', 'freeze', '--all'], p['runtime'] / 'logs' / f'freeze-{channel}.txt')
    write_json(stamp, identity)
    return python
