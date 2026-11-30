param([switch]$Check, [switch]$Test, [switch]$CPU, [Parameter(ValueFromRemainingArguments=$true)][string[]]$TrainingArgs)
$ErrorActionPreference = 'Stop'
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$root = $PSScriptRoot
$env:PYTHONHOME = $null
$env:PYTHONPATH = $null
$env:PYTHONUTF8 = '1'
Set-Location -LiteralPath $root
try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw '64-bit Windows is required.' }
    $arch = $env:PROCESSOR_ARCHITEW6432
    if (-not $arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
    if ($arch -ne 'AMD64') { throw "Supported platform: Windows x64. Detected: $arch. Native ARM64 is not yet validated." }
    $runtime = Join-Path $root '.runtime'
    $cache = Join-Path $root '.cache'
    New-Item -ItemType Directory -Force -Path $runtime,$cache | Out-Null
    $python = Join-Path $runtime 'python\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        # PSF's official NuGet distribution is relocatable and does not register a
        # Windows installation. It can coexist with another copy/version of Python.
        $package = Join-Path $cache 'python.3.12.10.nupkg'
        $partial = $package + '.part'
        $expectedSize = 14515433
        # Published NuGet catalog SHA512 for PSF python 3.12.10.
        $expectedHash = 'u9pNz2iKlCEbYtUJaKkbOPMF0LjR7NkCafdKhvigpPzrt8oWKgdTpHaR6z3wyWQAm9PYGUxv0Zr66NX9AeHMDw=='
        function Test-RuntimePackage([string]$file) {
            if (-not (Test-Path -LiteralPath $file)) { return $false }
            $stream = [IO.File]::OpenRead($file)
            $hasher = [Security.Cryptography.SHA512]::Create()
            try { $hash = [Convert]::ToBase64String($hasher.ComputeHash($stream)) }
            finally { $stream.Dispose(); $hasher.Dispose() }
            return ((Get-Item -LiteralPath $file).Length -eq $expectedSize -and $hash -eq $expectedHash)
        }
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $valid = Test-RuntimePackage $package
        for ($attempt = 1; -not $valid -and $attempt -le 3; $attempt++) {
            try {
                if (-not (Test-RuntimePackage $partial)) {
                    $offset = 0
                    if (Test-Path -LiteralPath $partial) { $offset = (Get-Item -LiteralPath $partial).Length }
                    if ($offset -ge $expectedSize) { Remove-Item -LiteralPath $partial; $offset = 0 }
                    Write-Host "Downloading official PSF Python runtime (14 MB), attempt $attempt; resuming at $offset bytes..."
                    $request = [Net.HttpWebRequest]::Create('https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg')
                    $request.Timeout = 90000
                    $request.ReadWriteTimeout = 90000
                    if ($offset -gt 0) { $request.AddRange($offset) }
                    $response = $request.GetResponse()
                    $mode = [IO.FileMode]::Create
                    if ([int]$response.StatusCode -eq 206) { $mode = [IO.FileMode]::Append }
                    $incoming = $response.GetResponseStream()
                    $outgoing = [IO.File]::Open($partial, $mode, [IO.FileAccess]::Write)
                    try { $incoming.CopyTo($outgoing) }
                    finally { $outgoing.Dispose(); $incoming.Dispose(); $response.Dispose() }
                }
                if (-not (Test-RuntimePackage $partial)) {
                    Remove-Item -LiteralPath $partial -ErrorAction SilentlyContinue
                    throw 'Python package integrity verification failed.'
                }
                Move-Item -LiteralPath $partial -Destination $package -Force
                $valid = $true
            } catch {
                if ($attempt -eq 3) { throw }
                Write-Host "Download interrupted: $_. Retrying..."
            }
        }
        if (-not $valid) { throw 'Official Python package verification failed.' }
        Write-Host 'Extracting private Python (no installer, administrator access or registry changes)...'
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $stage = Join-Path $runtime ('python-download-' + [Guid]::NewGuid().ToString('N'))
        [IO.Compression.ZipFile]::ExtractToDirectory($package, $stage)
        $stagedPython = Join-Path $stage 'tools\python.exe'
        $sig = Get-AuthenticodeSignature -LiteralPath $stagedPython
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
            throw 'Python executable signature verification failed. Nothing was executed.'
        }
        $source = [IO.Path]::GetFullPath((Join-Path $stage 'tools'))
        $target = [IO.Path]::GetFullPath((Join-Path $runtime 'python'))
        $boundary = [IO.Path]::GetFullPath($runtime) + [IO.Path]::DirectorySeparatorChar
        if (-not $source.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase) -or -not $target.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Unsafe Python extraction target.'
        }
        Move-Item -LiteralPath $source -Destination $target
    }
    & $python -I (Join-Path $root 'portability\runtime_probe.py')
    if ($LASTEXITCODE -ne 0) { throw 'Private Python is incomplete or incompatible.' }
    $runArgs = @()
    if ($Check) { $runArgs += '--check' }
    if ($Test) { $runArgs += '--test' }
    if ($CPU) { $runArgs += '--cpu' }
    & $python (Join-Path $root 'portable.py') @runArgs @TrainingArgs
    if ($LASTEXITCODE -ne 0) { throw "Startup failed (exit $LASTEXITCODE). See .runtime\logs and the diagnostic above." }
} catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    exit 1
}
