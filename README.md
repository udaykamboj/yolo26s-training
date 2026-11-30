# Portable YOLO26s fuel detector

Double-click **Start.cmd** on Windows 10/11 x64 to prepare the runtime,
validate the existing HBB dataset, verify YOLO inference and start training.
Copy the entire folder together. First use needs internet unless the required
runtime package, wheel caches and weights are included. No system Python,
development tools or CUDA toolkit are required. NVIDIA GPU acceleration is
selected automatically; CPU is only a fallback if acceleration cannot pass checks.

## Clone and run

The public repository is [udaykamboj/yolo26s-training](https://github.com/udaykamboj/yolo26s-training).
It includes all original images and labels. No separate dataset download is
required. GitHub's Download ZIP also works after extracting the entire archive.

```powershell
git clone https://github.com/udaykamboj/yolo26s-training.git
cd yolo26s-training
.\Start.cmd
```

The first GPU setup downloads the matching official PyTorch wheel and other
packages. The selected GPU name and VRAM are shown before training. The source
repository contains about 1.3 GB of data; cloning will take time. Each source
file is under GitHub's regular per-file size limit. No Git LFS is required.
Generated runtimes, caches, processed copies, downloaded weights and training
results are ignored by Git; the original `data/` is included byte-for-byte.

## Your existing data

`data/` is read-only. The inspected source contains **3,038 images**, 3,038
matching HBB labels and `classes.txt` (`fuel`), for **6,077 files** total:

| Folder | Images |
|---|---:|
| frc-2026-rebuilt-fuel-detection-qtyrs | 363 |
| frc-fuel-combined | 1,845 |
| fuel-2-0 | 136 |
| fuel-detection-3thvf | 71 |
| fuel-detection-zsj05 | 65 |
| fuel-detector-pm5ww | 58 |
| synthetic fuel/images | 500 |

All 3,038 image/label pairs passed validation, with 41,513 boxes. There were
no original dataset YAML files, archives or train/validation/test splits.
No re-export or HBB conversion is performed. Existing annotations are retained.

All dataset-derived files go to **`processed Data/`**, following the final
source-data instruction. Protected image/label copies prevent Ultralytics caches
or repairs from reaching the originals. Compatibility checks found **11 JPEGs
requiring repair and 5 duplicate annotation rows across 4 label files**. Only
the copies are adjusted: JPEGs use Ultralytics' Pillow repair operation, and
identical float32 HBB rows retain their first occurrence. This leaves **41,508
effective training boxes** from 41,513 original rows. All 3,038 images, class
names and split membership are retained. Detailed changes and both source/copy
hashes are recorded in `compatibility.json` and `manifest.json`.
Matching processed copies, including repairs, are reused. Missing/altered copies
are restored. No source images or annotations are dropped, renamed or edited.

For these unsplit inputs, deterministic splits keep recognized video sequences
and byte-identical images together. Filename grouping is a heuristic, not a
guarantee of scene independence. YAML/directory splits in other prepared
datasets are preserved. Generated `data.yaml` and `manifest.json` record
classes, content hashes, membership and counts. Generated absolute paths are
refreshed from the current project directory at startup.

## Optional commands

Double-click starts the default 100-epoch run. In an existing terminal:

```powershell
.\Start.cmd -Check
.\Start.cmd -Check -CPU
.\Start.cmd --smoke-train
.\Start.cmd --epochs 50 --batch 4
.\Start.cmd --data "E:\My dataset\data.yaml"
.\Start.cmd --mode val --model "runs/detect/fuel-yolo26s/weights/best.pt" --split test
.\Start.cmd --mode predict --model "runs/detect/fuel-yolo26s/weights/best.pt" --input "sample.jpg"
.\Start.cmd -Test
```

Paths are project-relative unless absolute. Explicit missing resources fail;
no other dataset/model is substituted. Custom checkpoints must be trusted local
files. Training results are in `runs/detect/fuel-yolo26s*/weights/best.pt`.
Workers scale to CPU count; CPU automatic batch defaults to one. Full precision
avoids an extra AMP reference-model download. Ctrl+C stops training. One managed
launch per project is allowed at a time.

`train.py` also invokes managed startup when run with a real Python.
`prepare_dataset.py` without arguments prepares the existing dataset without
model downloads/training. Its previous explicit `--source ... --output ...`
synthetic-set ZIP export remains available for separate images/labels/sets
sources. Export outputs and temporary files must now be inside `processed Data/`.
That legacy export is unnecessary for the supplied dataset.

## Configuration and discovery

`portable.config.json` centralizes portable paths, package versions, expected
classes, optional external search roots, exact model identity and training
defaults. Included data needs no configuration. Machine details stay in
Git-ignored `.runtime/`.

The local `data/` folder is authoritative. If absent, discovery searches
configured roots, the project parent, user folders and bounded drive roots.
External candidates must match the release content fingerprint or previously
validated image/label content. The bundled release must contain exactly 3,038
images with matching content; an incomplete clone stops before training.
Unknown or ambiguous external data requires `--data`; class names alone
cannot identify a dataset safely. Search limits and external roots are
configurable. Deep or inaccessible storage may need a location hint.

YAML splits, image-list manifests, class IDs, image/label pairs, image
readability and finite normalized HBB coordinates are validated. YAML download
scripts are never run. Stale YAML roots fall back to the YAML directory only
when all split references resolve there. Existing split membership is preserved.
A single ZIP-only source can be safely extracted under `processed Data/archives/`;
multiple archives require explicit selection. No archive is needed here.
Optional dataset.download URL/SHA256/size settings support separately hosted
datasets if a future distribution omits data/. export_dataset.py can create a
verified source archive under processed Data/distribution/; it is not run by
default and is unnecessary for this repository.

## Runtime and acceleration

| Location | Purpose |
|---|---|
| .runtime/python | Private, relocatable CPython 3.12.10 |
| .runtime/envs | Isolated CPU/CUDA environments; rebuilt after relocation/conflicts |
| .cache | Verified Python package, pip cache and SHA256-verified wheelhouses |
| models | Exact official YOLO26s checkpoint |
| processed Data | Dataset copies, extraction, manifests and validation reports |
| runs | Training, validation and inference outputs |

The official Python Software Foundation NuGet distribution is verified against
its published SHA512 and the Python executable's Authenticode signature. It is
extracted locally without registering a Windows installation or changing PATH. Ultralytics 8.4.0, PyTorch 2.6.0 and TorchVision 0.21.0
are the pinned compatibility profile. Dependencies are resolved as one set,
using wheels only, cached and recorded in `.runtime/logs/freeze-*.txt`.
Version requirements, imports, native operators and `pip check` must pass.
No source builds or CUDA SDK installation are performed. A failed native import
triggers an attempt to install Microsoft's signed C++ redistributable without
explicit elevation; Windows policy can still block it.

All Windows display adapters are inventoried. NVIDIA queries report driver,
VRAM and compute capability where available. Driver capability parsing accepts
both `CUDA Version` and `CUDA UMD Version` labels. Windows AdapterRAM can truncate
large VRAM values; NVIDIA's query is authoritative for NVIDIA devices.
CUDA channels are discovered from official PyTorch indexes and filtered by
driver capability and exact pinned Python/Windows wheel availability.
Each CUDA device is tested with convolution, backward, synchronization and
TorchVision NMS; the working device with most free memory is selected.
The actual YOLO model must pass inference. Automatic GPU failure falls back
to a separately verified CPU environment. Hardware is checked on each launch.

The supported training acceleration path is NVIDIA CUDA. AMD/Intel adapters
are detected but use CPU; this implementation does not claim DirectML,
Windows ROCm or Intel XPU training support. Unsupported NVIDIA architectures
also use CPU. Drivers, OS upgrades and incompatible hardware cannot be fixed
by pip. Windows ARM64, 32-bit Windows and non-Windows managed setup are not
currently supported. First setup can download several GB and use considerably
more disk space if both CPU and CUDA runtimes are retained.

Weights use published SHA256/size verification, atomic replacement, retries,
HTTP range resumption and verified HTTPS using the native Windows certificate store. This also applies
to CUDA index discovery and third-party resource downloads. Certificate and
hostname verification remain enabled; no insecure download option is used.
Matching verified weights are reused. Cached
wheelhouses allow offline environment rebuilding after a successful setup.
Keep caches if offline portability matters.

For failures, inspect terminal output, `.runtime/logs/startup-error.txt`,
`install-*.log`, `hardware.json`, `compute.json` and `resolved.json`.
Retry interrupted startup; do not modify `data/` to troubleshoot.

## Verification and upstream references

See [PORTABILITY_REPORT.md](PORTABILITY_REPORT.md) for the change inventory,
actual test results and remaining unverified scenarios.
`Start.cmd -Test` runs standard-library tests and skips library-dependent
dataset tests if their modules are absent. Inside a prepared environment,
`python -m unittest discover -s tests -v` runs the full suite.

Official references:
[PyTorch installation](https://pytorch.org/get-started/locally/),
[Ultralytics training](https://docs.ultralytics.com/modes/train/),
[Official Python runtime distributions](https://docs.python.org/3.12/using/windows.html#the-nuget-org-packages),
[YOLO assets and checksums](https://github.com/ultralytics/assets/releases/tag/v8.4.0).

