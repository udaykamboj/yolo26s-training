# Portability audit and verification

This project is prepared for cloning on a compatible Windows x64 computer and
starting with `Start.cmd`. The default selects a verified NVIDIA GPU. No model
training epoch was run on the author's PC during this work.

## Source-data audit

The original `data/` contains 6,077 files: 2,538 JPGs, 500 PNGs, 3,038 HBB label
files and `classes.txt`. There are 41,513 annotated boxes, all in class `fuel`.
All images and labels passed validation. No original YAML, archive or split
definitions existed. The synthetic 500-image source was added during the audit
and is included in the final counts.

Every source file's SHA256 was recorded before processing and checked again
after GPU/data validation: all 6,077 were unchanged, with no extra source files.
Original HBB annotations were used without conversion, resizing or re-export.

The subsequent full Ultralytics reader check identified 11 JPEGs needing its
standard Pillow repair and 5 exact duplicate HBB rows across 4 label files.
Those changes are applied only to processed copies and recorded with source
and processed hashes in compatibility.json/manifest.json. All 3,038 images
remain; the effective annotation count is 41,508. Original annotations, class
names and split membership remain intact. Cached repaired/normalized copies
are verified and reused rather than repeatedly regenerated.

The generated split is train=2,884, val=56, test=98. Grouping recognized frame
sequences and identical images creates 496 independent filename/content groups;
there are 464 byte-identical image duplicates, all retained. Groups are hashed
to the configured split probabilities, so image counts do not necessarily match
80/10/10, especially for large video groups. Grouping cannot establish complete
scene independence without acquisition metadata. No existing user splits were
changed because none were present.

Dataset copies are necessary to protect originals from Ultralytics' automatic
cache writes and possible image repairs. They live only under `processed Data/`.
The normalization pass adjusted 15 copied files. The final full GPU preflight
then reused every processed copy with zero additional files copied, including
the repaired JPEGs and normalized labels. A final SHA256 comparison confirmed
all 6,077 original source files were still unchanged after that processing.
The release content fingerprint also detects incomplete or changed uploads.

## File-by-file change inventory

| File | Change and purpose |
|---|---|
| Start.cmd | One double-click entry; quoted location, argument forwarding, failure pause and correct exit status. |
| bootstrap.ps1 | Windows/architecture checks; private PSF NuGet Python download with published SHA512 and executable signature checks, retries/resumption and no registry installation; avoids inherited Python/module-path assumptions. |
| portable.py | Managed setup orchestration, CLI, preflight, GPU/CPU selection, model inference and real dataset sample loading; no training during check mode. |
| portable.config.json | Central portable paths, version profile, expected dataset identity, optional external/download sources, exact model checksum and training defaults. |
| portability/__init__.py | Defines the local portability package. |
| portability/config.py | Resolves paths from actual source location, confines writable outputs, sets local caches/settings and removes conflicting package/Python environment variables. |
| portability/environment.py | Creates/rebuilds/reuses isolated environments; official PyTorch/PyPI wheels, resolver constraints, cache hashes, package/import/operator checks, pip check, freeze logs and signed Microsoft native-runtime repair attempt. |
| portability/hardware.py | Inventories all Windows adapters and NVIDIA metadata; discovers CUDA channels from driver/wheel evidence; runs CPU/GPU convolution, backward, synchronization and NMS checks; selects a working device by free memory. |
| portability/datasets.py | Validates source classes/images/HBB labels, resolves YAML/manifests/splits, discovers external data by content, handles safe ZIP staging, deterministic splits and reusable protected dataset copies. |
| portability/models.py | Finds the exact requested checkpoint; official pretrained model lookup/download without silently selecting another model. |
| portability/downloads.py | Atomic HTTPS resource downloads with SHA256/size checks, range resumption, retry, complete-partial recovery and verified cache reuse. |
| portability/network.py | Native Windows HTTPS trust using pip's bundled truststore, including missing-intermediate-chain handling; keeps certificate/hostname validation enabled without an extra package installation. |
| portability/locking.py | Prevents concurrent launchers from rebuilding the same runtime/dataset cache. |
| portability/runtime_probe.py | Verifies managed Python version, architecture and bootstrap standard-library modules without fragile inline shell quoting. |
| train.py | Retains training behavior through managed startup, portable outputs, automatic worker/batch defaults and selected device; adds validation/prediction entry paths and disables extra AMP model downloads. |
| prepare_dataset.py | Default uses the existing dataset; preserves the explicit legacy synthetic-set export; confines all export/temp files to processed Data. |
| export_dataset.py | Optional verified archive for separate distribution, generated only on request under processed Data; unnecessary for the included GitHub dataset. |
| requirements.txt | Pins the tested Ultralytics/Torch/TorchVision compatibility profile and constrains supporting packages. |
| tests/test_portability.py | Tests source protection, split identity, label validity, safe archives, hardware selection, download integrity/resumption, environment relocation/reuse and training argument routing. |
| .github/workflows/portable-tests.yml | Runs lightweight Windows CI tests without downloading the source dataset or GPU packages; performs no training. |
| .gitignore | Includes original data while excluding environments, caches, processed copies, model weights, bytecode and runs. |
| .gitattributes | Keeps script line endings appropriate and disables text conversion for all original data bytes. |
| README.md | Replaces stale instructions for a missing synthetic export with the real dataset, clone/run workflow, diagnostics, supported hardware and limitations. |
| PORTABILITY_REPORT.md | Records this audit, implementation inventory and actual verification scope. |

## Executed verification

- Fresh project-private Python provisioned without relying on the system Python
  alias, which did not provide a working interpreter.
- Isolated CPU and CUDA environments installed from initially missing packages;
  required versions, imports, native operators and `pip check` passed.
- Repeated launch reused verified environments instead of reinstalling packages.
- NVIDIA driver/VRAM/compute inventory worked on the available GTX 1060 6 GB;
  its CUDA convolution, backward pass, NMS and YOLO26s inference passed.
- An explicit CPU environment passed model inference as a fallback check.
- `Start.cmd -Check` passed with the CUDA runtime, all 3,038 real pairs,
  verified pretrained weights and YOLO reading every train/val/test example,
  with exact expected image and normalized annotation counts. It loads one
  sample from each split without an optimizer update or training epoch.
- Default included data passed the release fingerprint and original-file hash
  comparison. Processed data was reused without extra copies.
- A clean launcher copy in a directory containing spaces, `&` and non-ASCII text
  provisioned the official relocatable Python runtime and ran the test suite.
  No project runtime existed in that copy at the start. Library-dependent tests
  correctly skipped there; the full suite ran in the managed ML environment.
- Legacy CLI flags and help forwarding were checked through Start.cmd.
- Unit tests cover moved-environment rebuild versus compatible reuse, CPU
  fallback selection, driver/wheel-channel filtering, device validation,
  deterministic grouping across relocated paths, missing explicit resources,
  ZIP traversal rejection, invalid/nonfinite HBB values, checksum failures,
  interrupted/complete downloads, source integrity and GPU training argument
  routing. Training calls in unit tests are mocked and do not train a model.
- The final local suite passed all 16 tests with no skips in the managed ML
  environment. A separately relocated model/dataset preflight uses a synthetic
  12-image fixture, preserving the original source data.
- The first GitHub Windows CI run exposed a short-name temporary-directory
  mismatch in test fixtures. Canonicalizing the fixture root fixed it; runtime
  project roots were already canonicalized. The workflow uses current official
  action versions and runs without downloading the real dataset or GPU wheels.
- [GitHub Windows CI passed all 16 tests](https://github.com/udaykamboj/yolo26s-training/actions/runs/46355645102)
  for the initial portability implementation commit deab0ab. No GPU training runs in CI.
- The public GitHub tree was verified against every local Git blob: all 6,100
  source/code files matched, including all 6,077 original dataset files.

## Remaining limits and unverified scenarios

### Follow-up from the destination RTX 4070

The friend's NVIDIA-SMI output used `CUDA UMD Version: 13.3`. The initial
detector only matched `CUDA Version`, incorrectly selecting a CPU environment.
Both label formats are now recognized and covered by regression tests; GPU
models and CUDA runtime versions remain dynamically selected.

The destination also reported CERTIFICATE_VERIFY_FAILED while downloading the
official weights. Project downloads and application-level third-party HTTPS
now use native Windows trust through the truststore already bundled with pip
and ensurepip. The base private NuGet Python, with site packages disabled,
successfully reached the official PyTorch index and redirected model URL using
that path. Certificate and hostname checks remain mandatory. CUDA discovery
network failures now produce a network diagnostic rather than treating an
unverified index as evidence of GPU incompatibility. Installation logs flush
after every line. All 21 local tests pass, including both driver-output formats,
verified TLS settings, offline cached CUDA evidence and certificate-error
classification. The destination must rerun startup to verify its own trust
chain and GPU execution; the friend's GPU has not been remotely controlled.

### Platform and runtime limits

No second physical PC or RTX 4070 was available. Its real driver, disk/network
policies and training run remain to be verified on the destination. The launcher
performs the same hardware/operator/model checks there before training; current
machine device IDs and paths are not committed as runtime assumptions.

No training epoch or optimizer update was run on the provided dataset, following
the user's instruction to prepare this PC for the friend's GPU. Actual
convergence, final accuracy, VRAM-dependent automatic batch sizing and long-run
stability are therefore not claimed as tested.

The supported managed platform is Windows 10/11 x64. CUDA is the supported
acceleration backend for this pinned Ultralytics training implementation.
AMD/Intel adapters are inventoried but use CPU; native DirectML/ROCm/XPU training
is not implemented. Architectures outside the pinned PyTorch wheel's support
fall back to CPU. Windows ARM64 and non-Windows managed setup are not supported.

GPU drivers and OS repairs can require administrator involvement and cannot
always be installed safely by the application. The Microsoft runtime repair
path is implemented but was not required on this machine, so a vanilla Windows
installation lacking those native components was not physically tested.

First-run internet and sufficient disk space are required unless all relevant
caches are carried along. Proxy restrictions, offline certificate verification,
very long Windows paths and inaccessible storage policies can still prevent
setup. External discovery is bounded and requires a content match; ambiguous
or unknown resources require a path hint. Optional separately hosted dataset
downloads are implemented but no external dataset host is configured because
this repository includes the original data.

The source dataset is approximately 1.3 GB; its largest individual file is
8,498,698 bytes. It uses regular Git files, not Git LFS. Public publication
includes the images and annotations as explicitly requested. Generated runtime
files, cache packages, processed data and training outputs are excluded.
