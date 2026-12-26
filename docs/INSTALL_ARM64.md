# ARM64 installation for CellViT++ inference

This document recreates the native ARM64 GPU inference environment used on
NVIDIA GB10 / DGX Spark-class machines (`linux-aarch64`, CUDA 13). It leaves
upstream `environment.yaml`, `requirements.txt`, and `check_environment.py`
unchanged.

Whole-slide runtime, memory and reproducibility measurements are in
[BENCHMARK_ARM64.md](BENCHMARK_ARM64.md).

The ARM64 installation is independent of the Ray scheduling
implementation. This branch keeps the upstream inference scheduler. The
20-core GB10 test machine required a separate Ray scheduling fix for
successful whole-slide inference. That fix is submitted in
[PR #47](https://github.com/TIO-IKIM/CellViT-plus-plus/pull/47).

The local environment name is `cellvit`. The repository files keep the ARM64
suffix so the procedure can be reused on other aarch64 hosts.

## Scope

This procedure installs the inference stack only:

- Python 3.11
- PyTorch 2.13.0+cu130 and torchvision 0.28.0+cu130
- CuPy, cuCIM, OpenSlide, PathoPatch, Ray
- CellViT inference imports

It does **not** install training, TensorFlow, Jupyter, W&B, the viewer, or the
annotation tool. The install steps themselves do **not** download model
checkpoints or example slides. Phase 3 inference validation is documented
separately below.

## Compatibility constraints

These pins are required for CellViT++ inference on ARM64:

| Component | Choice | Reason |
|---|---|---|
| Python | 3.11 | Matches current CUDA 13 wheels and PathoPatch |
| NumPy | 1.26.4 | Shapely 1.8.5 requires NumPy `<2` |
| Shapely | 1.8.5 | Overlap cleaner uses Shapely 1.x `STRtree.query()` geometries and `.uid` |
| cuCIM | 26.04.00 CUDA 13 | 26.10 requires NumPy `>=2` |
| CuPy | 13.6.0 CUDA 13 | Compatible with cuCIM 26.04 and GB10 |
| OpenCV | 4.11.0 headless | 4.12/4.13 pip wheels require NumPy 2 on CPython 3.11 |
| Pydantic | 1.10.22 | PathoPatch `LivePatchWSIConfig` uses Pydantic v1 `@validator` |
| Ray | 2.55.0 | Ray 2.56+ requires Pydantic v2, which breaks PathoPatch |
| Rasterio | 1.4.4 pip | conda Rasterio needs a newer GEOS than Shapely 1.8.5 |
| PathoPatch | 1.0.2 `--no-deps` | Published pins cannot coexist with this GPU stack |

PathoPatch uses cuCIM when it is importable and otherwise falls back to
OpenSlide. This environment installs both.

Ray 2.61.0 was tested first and failed to start because its dashboard import
requires Pydantic v2. Ray 2.55.0 is the newest release with a CPython 3.11
aarch64 wheel that still supports Pydantic v1.

Do not set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` in advance. Evaluate checkpoint
loading when a model file is actually present. PyTorch 2.6+ defaults
`torch.load()` to weights-only mode.

## Recreate from scratch

Use Miniforge/Mamba. Do not modify existing environments, system CUDA, or the
NVIDIA driver.

```bash
# 1. Create the conda/mamba environment
mamba env create -f environment_arm64.yaml

# If the environment already exists and you are rebuilding it:
# mamba env remove -n cellvit
# mamba env create -f environment_arm64.yaml

mamba activate cellvit

# 2. Keep NumPy on 1.26.4 for the rest of the install
printf 'numpy==1.26.4\n' > /tmp/cellvit-constraints.txt

# 3. Install an independent CUDA 13.0 PyTorch build
pip install --constraint /tmp/cellvit-constraints.txt \
  torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu130

# 4. Install the remaining inference packages
pip install --constraint /tmp/cellvit-constraints.txt \
  -r requirements_arm64_inference.txt

# 5. Install PathoPatch without its published dependency pins
pip install --no-deps pathopatch==1.0.2
```

`opentile==0.12.0`, pulled in by `wsidicomizer==0.14.1`, requires Pillow
`>=10.1.0,<11`. The validated environment therefore uses Pillow 10.4.0.
`environment_arm64.yaml` now pins conda-forge `pillow=10.4.0`, which a
dry-run resolved on `linux-aarch64` without additional package conflicts.
The original working environment first installed conda Pillow 13.0.0 and
later replaced it with pip Pillow 10.4.0. That working environment was not
rebuilt for this documentation update. An independent recreation later
installed conda-forge Pillow 10.4.0 from the current YAML pin.

## Validate

From the repository root:

```bash
mamba activate cellvit
python check_environment_arm64.py
pip check
```

`check_environment_arm64.py` covers:

1. Environment imports
2. PyTorch GPU matmul, FP16 autocast, and convolution
3. Inference-module imports, including PathoPatch live loading
4. CuPy GPU add and cuCIM GPU filter, without example slides
5. Ray worker import of `DetectionCellPostProcessorCupy`

## CUDA driver, conda CUDA packages and PyTorch wheels

These CUDA identifiers are related, but they are not the same version
number:

- The NVIDIA driver reports the maximum CUDA version it supports. On the
  tested GB10 host, `nvidia-smi` reported driver `580.196.07` and CUDA
  `13.0`.
- PyTorch `2.13.0+cu130` is a CUDA 13.0 wheel. It ships its own CUDA 13.0
  userspace runtime and does not use the conda `cuda-version` package as
  its runtime.
- conda-forge `cuda-version` is a metapackage that selects matching CUDA
  library builds for packages such as CuPy. The validated environment
  installed `cuda-version=13.5`, which pulled conda `cuda-cudart 13.5.76`
  and `cuda-nvrtc 13.5.79`.
- RAPIDS `cucim=26.04.00` is selected by the `cuda13` build string, not by
  the exact `13.0` or `13.5` patch version.

`cuda-version=13.5` is therefore not required by the NVIDIA driver CUDA
13.0 report, and it is not required by the PyTorch cu130 wheel. It is the
conda CUDA library line that was actually installed and used for the
validated CuPy/cuCIM stack. A dry-run with `cuda-version=13.0` also solved
on this host and selected `cuda-cudart 13.0.96`, but that combination was
not installed or runtime-tested. The pin is kept at 13.5 so recreation
matches the tested environment rather than the driver banner.

The driver must be new enough to run CUDA 13 userspace code. A newer conda
CUDA 13.5 runtime can still run on a driver whose advertised CUDA version
is 13.0, which is what happened on the tested host. This is a
compatibility observation for that driver, not a claim that every CUDA
13.0 driver will accept every later 13.x userspace library.

## Tested hardware and software

The installation and inference checks in this document were performed on:

- NVIDIA GB10, compute capability 12.1, driver 580.196.07
- Ubuntu 24.04 `linux-aarch64`, 20 CPU cores, 121 GiB unified memory
- conda environment `cellvit`, Python 3.11.18
- PyTorch 2.13.0+cu130 and torchvision 0.28.0+cu130
- Ray 2.55.0

The following were not tested: other ARM64 GPUs, AMD64 hosts, discrete
RTX GPUs, a second physical GB10 machine, training, and the viewer or
annotation tool. An independent recreation on the same GB10 host is
recorded below.

## Successful package versions

Recorded from the working `cellvit` environment:

| Package | Version | Source |
|---|---|---|
| Python | 3.11.18 | conda-forge |
| numpy | 1.26.4 | conda-forge |
| shapely | 1.8.5 | conda-forge |
| geos | 3.11.1 | conda-forge |
| pydantic | 1.10.22 | conda-forge |
| cucim | 26.04.00 CUDA 13 | rapidsai |
| cupy | 13.6.0 | conda-forge |
| cuda-version | 13.5 | conda-forge |
| openslide | 4.0.1 | conda-forge |
| openslide-python | 1.4.7 | pip |
| scikit-image | 0.26.0 | conda-forge |
| scipy | 1.16.3 | conda-forge |
| pandas | 3.0.6 | conda-forge |
| matplotlib | 3.11.2 | conda-forge |
| pillow | 10.4.0 | pip in the validated environment; conda pin for recreation |
| torch | 2.13.0+cu130 | pip, PyTorch CUDA 13.0 index |
| torchvision | 0.28.0+cu130 | pip, PyTorch CUDA 13.0 index |
| opencv-python-headless | 4.11.0.86 | pip |
| rasterio | 1.4.4 | pip |
| ray | 2.55.0 | pip |
| timm | 1.0.32 | pip |
| numba | 0.68.1 | pip |
| einops | 0.8.2 | pip |
| ujson | 6.1.0 | pip |
| pathopatch | 1.0.2 | pip `--no-deps` |
| pydicom | 2.4.4 | pip |
| wsidicom | 0.20.4 | pip |
| wsidicomizer | 0.14.1 | pip |

## `--no-deps` and `pip check` exceptions

PathoPatch 1.0.2 is installed with `--no-deps` because its metadata requires
`numpy<1.24`, `pydantic==1.10.4`, `rasterio==1.3.5.post1`, and
`setuptools<=65.6.3`. Those pins conflict with Python 3.11, current
setuptools, and the ARM64 GPU stack. Runtime imports succeeded with:

- numpy 1.26.4
- pydantic 1.10.22
- rasterio 1.4.4
- setuptools 84.2.1

The PathoPatch runtime dependencies were installed explicitly, including
OpenSlide Python bindings, OpenCV, Rasterio, Matplotlib, scikit-image, and the
DICOM packages used by PathoPatch metadata.

Ray is pinned to 2.55.0 rather than current Ray because PathoPatch still
requires Pydantic v1. Ray 2.55.0 emits a deprecation warning for Pydantic v1
and continues to run.

Expected `pip check` messages after a successful install:

- `cucim` asks for pip packages `cupy-cuda13x` and `nvidia-nvimgcodec-cu13`.
  This environment uses the conda CUDA 13 builds of CuPy and cuCIM instead.
- PathoPatch version-pin warnings listed above.
- `nvidia-cusparselt-cu13` reports that it is not supported on this platform.
  PyTorch GPU compute still succeeded on GB10.

Phase 3 runtime assessment of those warnings:

| Warning | Classification | Runtime result |
|---|---|---|
| `cucim` requires `cupy-cuda13x` | Conda/pip metadata discrepancy | conda `cupy 13.6.0` imports and runs on GPU |
| `cucim` requires `nvidia-nvimgcodec-cu13` | Conda/pip metadata discrepancy | conda `libnvimgcodec 0.7.0` is present; `CuImage` read `JP2K-33003-2.svs` |
| PathoPatch NumPy/Pydantic/Rasterio/setuptools pins | Unused published pins after `--no-deps` | PathoPatch live WSI loading and inference succeeded |
| `nvidia-cusparselt-cu13` unsupported platform | Wheel-tag metadata (`manylinux2014_sbsa`) | `torch.backends.cusparselt.is_available()` is true; 2:4 sparse matmul ran |

These warnings were left in place. The working environment was not changed
to silence `pip check`.

| Warning class | Examples | Action |
|---|---|---|
| Conda/pip naming differences | `cupy-cuda13x`, `nvidia-nvimgcodec-cu13` | Keep conda CUDA 13 CuPy/cuCIM builds |
| Intentionally overridden constraints | PathoPatch `--no-deps` pins | Keep explicit runtime packages |
| Package metadata discrepancies | `nvidia-cusparselt-cu13` wheel tag | Keep if GPU compute succeeds |
| Genuine runtime compatibility risks | none confirmed in the validated inference run | Do not change pins only to silence warnings |

`shapely` is installed from conda as 1.8.5. Import metadata may report
1.8.5.post1. The overlap-cleaner check uses the Shapely 1.8 `STRtree`
API.

## Recreating the environment on another GB10 host

The documented commands are sufficient to attempt recreation on another
compatible `linux-aarch64` GB10 system with a CUDA 13-capable NVIDIA
driver, Miniforge/Mamba, and network access to conda-forge, rapidsai and
the PyTorch cu130 wheel index. Exact rebuildability still depends on those
channels continuing to publish the pinned builds.

An independent recreation was later performed on the same GB10 host:

1. A new environment, `cellvit-repro`, was created from
   `environment_arm64.yaml`. The existing `cellvit` environment was left
   untouched and was not cloned.
2. The documented commands were followed from `mamba env create` through
   `python check_environment_arm64.py` and `pip check`.
3. Runtime package versions were compared with the working `cellvit`
   environment.
4. One batch-4 CellViT-SAM-H inference run was then performed with the
   same example slide, checkpoint, GeoJSON export and graph export used
   in the earlier validation. That recreate used a working Ray
   scheduling fix. The unmodified upstream scheduler was not used for
   this whole-slide run.

With warm conda and pip caches, the recreation took about 1 minute 54
seconds: 7.6 s for `mamba env create`, 62.5 s for the PyTorch wheels,
9.6 s for the remaining pip requirements, and 0.3 s for PathoPatch. A
cold-cache install on another machine will take longer. The recreated
environment occupied 8.63 GiB after installation.

`check_environment_arm64.py` passed. `pip check` reported the same seven
metadata warnings already listed above. Runtime versions agreed with
`cellvit` for Python 3.11.18, NumPy 1.26.4, Shapely 1.8.5.post1,
Pydantic 1.10.22, Pillow 10.4.0, cuCIM 26.04.00, CuPy 13.6.0, Ray 2.55.0,
PyTorch 2.13.0+cu130 and torchvision 0.28.0+cu130. Pillow 10.4.0 came
from conda in the recreation and from pip in the original working
environment. The unpinned transitive conda package `charls` resolved to
2.4.6 in the recreation and 2.4.5 in `cellvit`.

The batch-4 recreation run detected 37933 nuclei: Connective 34333,
Inflammatory 3563, Neoplastic 37. Detection JSON, segmentation JSON and
the graph file were bitwise identical to the earlier Phase 4A batch-4
outputs. Embeddings were bitwise identical at shape `(37933, 1280)`.
The GeoJSON files differed only in the random UUID `id` fields generated
at export time. Wall-clock runtime was 725.8 s, compared with 724.6 s
for the earlier batch-4 benchmark. Peak PyTorch allocated and reserved
memory matched exactly.

This recreation used one GB10 host, one example slide and one checkpoint.
It does not show that another physical machine, driver, or package-channel
state will rebuild identically.

## Ray scheduling requirement on this host

`BatchPoolingActor` is declared as `@ray.remote(num_cpus=8, num_gpus=0.1)`.
Upstream inference requests at least four actors. Ray is initialised with
`cpu_count - 2` CPUs. This GB10 host has 20 cores, so Ray receives 18 CPUs
and only two of the requested 8-CPU actors can start. Extra actors stay
pending and `ray.get()` waits forever after the patch loop.

The unmodified upstream scheduler did not complete whole-slide inference
on this machine. The successful Phase 3 validation, Phase 4A benchmarks
and independent `cellvit-repro` recreation all used a working Ray
scheduling fix. Those original runs used the earlier scheduler
implementation that estimated Ray CPUs from the host CPU count before
`ray.init`. On this 20-core host that earlier fix started 2 actors with
8 CPUs each.

This ARM64 installation branch does not contain the scheduling fix. The
fix is submitted separately in
[PR #47](https://github.com/TIO-IKIM/CellViT-plus-plus/pull/47). Users on
CPU-constrained machines, including hosts with fewer than 34 cores, may
need PR #47 until that change is incorporated upstream. Installing the
ARM64 environment alone is not sufficient for whole-slide inference on
this 20-core host.

## Example data and checkpoint

The repository download script `cellvit/utils/download_example_files.py`
imports `pyvips`, which is outside this inference environment, and the
OpenSlide CMU host timed out from this machine. Equivalent files were
obtained as follows:

- `JP2K-33003-2.svs` and `CMU-1-Small-Region.svs` from the Hugging Face
  OpenSlide testdata mirror, then confirmed against the official CellViT
  Zenodo archive `test_database.zip`.
- Official archive: `https://zenodo.org/records/15094831/files/test_database.zip`
  - size `610757182`
  - MD5 `116673f93142df0dd846e142af05fc4c`
- Slide SHA-256:
  - `JP2K-33003-2.svs` `1a13cef86b55b51127cebd94a1f6069f7de494c98e3e708640d1ce7181d9e3fd`
  - `CMU-1-Small-Region.svs` `ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7`

The MIDOG `001.tiff` URL returned an HTTP 202 WAF challenge. MIDOG is unused
by the 40x SVS inference test.

Checkpoint:

- Source: `https://zenodo.org/records/15094831/files/CellViT-SAM-H-x40-AMP.pth`
- Record: CellViT-Models, DOI `10.5281/zenodo.15094831`
- Size: `2799319650` bytes
- MD5: `cdbd74fdba46f9552183d142683b8258` (matches Zenodo)
- SHA-256: `356418f19d9d478f164c7a31f85274584fefaa02355815c09f52346c658c8ec4`
- Zenodo publishes MD5 only; no official SHA-256 was available

Keep slides, checkpoints, and inference outputs out of Git. `*.svs`, `*.pth`,
`*.pt`, and `/test-results` are already ignored, except classifier heads.

## Successful 40x inference command

From the repository root, with the `cellvit` environment active:

```bash
export CUDA_VISIBLE_DEVICES=0
python ./cellvit/detect_cells.py \
  --model ./checkpoints/CellViT-SAM-H-x40-AMP.pth \
  --outdir ./test-results/x_40/phase3_samh_bs4 \
  --batch_size 4 \
  --geojson \
  --graph \
  process_wsi \
  --wsi_path ./test_database/x40_svs/JP2K-33003-2.svs
```

Default PanNuke classification is used when `--classifier_path` is omitted.
Do not pass `--enforce_amp`; the checkpoint sets `training.mixed_precision`
to `True`, so inference uses CUDA autocast with `float16`.

PyTorch 2.13 default `torch.load()` uses weights-only mode. The official
SAM-H checkpoint loaded with that default and required no global override.
`JP2K-33003-2_cells.pt` stores a `CellGraphDataWSI` object, so later reads
need a local allowlist:

```python
import torch
from cellvit.data.dataclass.cell_graph import CellGraphDataWSI

with torch.serialization.safe_globals([CellGraphDataWSI]):
    graph = torch.load("JP2K-33003-2_cells.pt", map_location="cpu")
```

## Phase 3 validation results

Host: NVIDIA GB10, driver 580.196.07, CUDA 13.0, environment `cellvit`.

### Whole-slide reading

`JP2K-33003-2.svs`:

- Dimensions: `32671 x 47076`
- Objective power: 40x
- MPP: `0.2498`
- Pyramid levels: 3, sizes `(32671, 47076)`, `(8167, 11769)`, `(2041, 2942)`

Identical regions read with OpenSlide and cuCIM had matching shapes. RGB
differences were at most 1 grey level, with mean absolute difference about
0.3. PathoPatch selected `cucim.CuImage` and `DeepZoomGeneratorCucim` for
patch extraction, and used OpenSlide for tissue masking. Otsu tissue
filtering kept 606 of 1750 grid patches at 1024 px with 64 px overlap.

### Output validation

Successful run outputs in `test-results/x_40/phase3_samh_bs4/`:

| File | Size (bytes) |
|---|---|
| `JP2K-33003-2_cell_detection.json` | 2887531 |
| `JP2K-33003-2_cells.json` | 25093558 |
| `JP2K-33003-2_cell_detection.geojson` | 672198 |
| `JP2K-33003-2_cells.geojson` | 17634578 |
| `JP2K-33003-2_cells.pt` | 194522877 |

- Nuclei after overlap cleaning: 37933
- Connective 34333 (90.51%), Inflammatory 3563 (9.39%), Neoplastic 37 (0.10%)
- Detection and segmentation counts, centroids, and types match
- All centroids and contour vertices lie inside the slide
- Overlap cleaner reduced 3155, then 23, then 0 overlapping cells
- No duplicate centroids within 4 px
- Graph embeddings: `(37933, 1280)` float32, positions `(37933, 2)`, no NaN/Inf
- Embedding rows correspond 1:1 with detection centroids

147 generated contours are Shapely-invalid because of ring
self-intersections. The repository reference segmentation GeoJSON has 146
similar invalid polygons. All 147 generated contours have positive area and
are repairable with `buffer(0)`.

### Reference GeoJSON comparison

Repository files `test_database/x40_svs/JP2K-33003-2_cell_detection.geojson`
and `JP2K-33003-2_cells.geojson` contain 37927 nuclei: Connective 34329,
Inflammatory 3562, Neoplastic 36. They were committed without checkpoint,
batch-size, or software-version metadata. They are comparison outputs, not
biological ground truth.

Generated versus reference detections:

- Count difference: 37933 vs 37927
- Same coordinate bounds: x `458–28406`, y `938–45693`
- Exact coordinate and type matches: 37815
- Matches within 2 px: 37921, with 37920 class agreements
- One matched pair differed in class: reference Connective, generated Inflammatory

The high spatial agreement is consistent with the same slide, SAM-H 40x
PanNuke model, and similar postprocessing. Small count and class differences
remain unexplained without the original reference command line.

### Performance

- Wall-clock runtime: 727.1 s
- Patch extraction and model loop: 704.9 s for 606 patches, 152 batches
- Throughput: 0.86 patches/s during the extraction loop; 0.83 patches/s over the full run
- Peak PyTorch GPU allocation: 11.56 GB allocated, 19.96 GB reserved
- Peak main-process RSS: 9.11 GiB
- `nvidia-smi` does not report GB10 framebuffer usage; unified memory is shared with the host

## Phase 4A batch-size benchmarks

Batch-size runtime, memory, throughput, output agreement and limitations
are documented in [BENCHMARK_ARM64.md](BENCHMARK_ARM64.md). On the tested
GB10 host, batch 4 is the memory-efficient setting and batch 16 is the
fastest measured setting. Those single-run results are not a statistical
comparison.

## Inference notes

- Export `CUDA_VISIBLE_DEVICES=0` rather than relying only on `--gpu`.
- See [BENCHMARK_ARM64.md](BENCHMARK_ARM64.md) for batch-size tradeoffs.
- On CPU-constrained machines, including this 20-core host, use the Ray
  scheduling fix from PR #47 until that change is incorporated upstream.
