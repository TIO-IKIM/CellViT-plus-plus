# ARM64 CellViT-SAM-H inference benchmarks

This report records single-run whole-slide inference measurements on one
NVIDIA GB10 host. It is a portable companion to
[INSTALL_ARM64.md](INSTALL_ARM64.md). Installation, environment pins and
`pip check` notes remain in the installation guide.

These results describe runtime and memory on the tested machine. They are
not a multi-run statistical study, and they do not establish biological
accuracy.

The published whole-slide measurements were collected with a working Ray
scheduling fix. The unmodified upstream scheduler did not complete
whole-slide inference on this 20-core host. Those original benchmark runs
used the earlier scheduler implementation. The scheduling fix is
independent of this ARM64 installation report and is submitted separately
in [PR #47](https://github.com/TIO-IKIM/CellViT-plus-plus/pull/47).

## Tested configuration

| Item | Tested value |
|---|---|
| Host | NVIDIA GB10, `linux-aarch64` |
| CPU | 20 cores (`os.cpu_count() == 20`) |
| Unified memory | 121 GiB system RAM |
| NVIDIA driver | 580.196.07 |
| Driver-reported CUDA | 13.0 |
| GPU compute capability | 12.1 |
| OS | Ubuntu 24.04, kernel `7.0.0-1028-nvidia` |
| Environment | conda `cellvit`, Python 3.11.18 |
| PyTorch | 2.13.0+cu130, torchvision 0.28.0+cu130 |
| Ray | 2.55.0 |
| Model | CellViT-SAM-H |
| Checkpoint | `CellViT-SAM-H-x40-AMP.pth` |
| Checkpoint MD5 | `cdbd74fdba46f9552183d142683b8258` |
| Slide | `JP2K-33003-2.svs` |
| Slide SHA-256 | `1a13cef86b55b51127cebd94a1f6069f7de494c98e3e708640d1ce7181d9e3fd` |
| Dimensions | 32671 x 47076 |
| Objective / MPP | 40x / 0.2498 µm per pixel |
| Classifier | default PanNuke head |
| AMP | checkpoint `training.mixed_precision=True` |
| Exports | GeoJSON and graph |
| Tissue patches | 606 of 1750 grid patches, 1024 px, 64 px overlap |

`nvidia-smi` reports framebuffer memory as `Not Supported` on this GB10
system. GPU allocated and reserved values below come from PyTorch CUDA
memory statistics. The available-memory decrease comes from host
`MemAvailable` and includes unified-memory use by the whole process tree,
not only the PyTorch caching allocator.

No AMD64, RTX 4090, or other ARM64 GPU host was used for these
measurements.

## Methodology

Each batch size was run once, sequentially, with the same slide,
checkpoint, AMP setting, GeoJSON export and graph export:

```bash
python ./cellvit/detect_cells.py \
  --model ./checkpoints/CellViT-SAM-H-x40-AMP.pth \
  --outdir ./test-results/x_40/phase4a_samh_bs4 \
  --batch_size 4 \
  --geojson \
  --graph \
  process_wsi \
  --wsi_path ./test_database/x40_svs/JP2K-33003-2.svs
```

Batch sizes 8 and 16 used the same command with the matching `--batch_size`
and output directory. `CUDA_VISIBLE_DEVICES=0` was set. `--enforce_amp` was
not used.

Wall-clock runtime is the elapsed time of the full `detect_cells.py`
process, including model load, tissue masking, inference, overlap cleaning
and export. Patch/model loop runtime is the interval from
`Extracting cells using CellViT...` to
`Waiting for final batches to be processed...`. Loop throughput is
`606 / loop_s`.

PyTorch peak allocated and reserved memory were recorded after the process
returned. Available unified memory was sampled from `/proc/meminfo` during
the run. The reported decrease is start `MemAvailable` minus the minimum
observed `MemAvailable`.

Warmed microbenchmarks measured cuCIM decode, GPU forward with AMP, and one
Ray postprocessing actor. Those stage timings are diagnostic. They are not
a substitute for the whole-slide loop.

Because each whole-slide configuration was measured once, the tables
support configuration comparison on this host only. They do not support
confidence intervals or claims of statistically significant speedups.

## Whole-slide results

Underlying values: [data/arm64_phase4a_wsi.csv](data/arm64_phase4a_wsi.csv)

| Batch | Wall (s) | Loop (s) | Loop patches/s | Allocated (GB) | Reserved (GB) | Available decrease (GB) | Min available (GB) | Nuclei |
|---|---|---|---|---|---|---|---|---|
| 4 | 724.6 | 702.0 | 0.86 | 11.56 | 19.96 | 25.7 | 73.9 | 37933 |
| 8 | 719.1 | 697.0 | 0.87 | 18.94 | 36.47 | 42.1 | 58.5 | 37933 |
| 16 | 693.0 | 668.7 | 0.91 | 33.74 | 52.80 | 60.1 | 40.3 | 37933 |

![Runtime versus batch size](figures/arm64_runtime.svg)

![Memory versus batch size](figures/arm64_memory.svg)

![Throughput versus batch size](figures/arm64_throughput.svg)

Regenerate the figures from the repository root:

```bash
python scripts/plot_arm64_benchmarks.py
```

The plotting script reads the CSV files and does not rerun inference.
Microbenchmark values are in
[data/arm64_phase4a_microbench.csv](data/arm64_phase4a_microbench.csv).

## Runtime and memory tradeoff

Batch 16 was the fastest measured configuration on this host. Compared
with batch 4, wall-clock runtime fell from 724.6 s to 693.0 s, a reduction
of about 4.36%. Loop throughput rose from 0.86 to 0.91 patches/s.

That speedup used substantially more memory:

- GPU memory allocated: 11.56 GB to 33.74 GB
- GPU memory reserved: 19.96 GB to 52.80 GB
- Available unified-memory decrease: 25.7 GB to 60.1 GB

Batch 4 is the memory-efficient option. Batch 8 sits between the two
measured endpoints. Batch 16 left 40.3 GB of unified memory available at
the sampled minimum, and swap remained below 1 MB, so the faster setting
was usable on this 121 GiB host. Systems with less unified memory, or with
other GPU jobs sharing the same memory pool, may prefer batch 4 or 8.

These single runs show a modest runtime gain and a large memory cost. They
do not show that batch 16 is universally optimal.

## Detection, classification and embeddings

All three batch sizes produced 37933 nuclei after overlap cleaning:

- Connective: 34333
- Inflammatory: 3563
- Neoplastic: 37

Detection JSON, segmentation JSON, graph positions and embeddings were
identical across batch sizes 4, 8 and 16, and matched the earlier batch-4
validation run. Graph embeddings were `(37933, 1280)` float32 with no
NaN or Inf values, and embedding rows corresponded 1:1 with detection
centroids.

This agreement shows that batch size did not change the generated outputs
in these runs. It does not measure biological accuracy.

## Reference output agreement

Repository files
`test_database/x40_svs/JP2K-33003-2_cell_detection.geojson` and
`test_database/x40_svs/JP2K-33003-2_cells.geojson` contain 37927 nuclei.
They were committed without checkpoint, batch-size or software-version
metadata. They are comparison outputs, not biological ground truth.

Generated versus reference detections from the batch-4 validation run:

- Count difference: 37933 vs 37927
- Exact coordinate and type matches: 37815
- Matches within 2 px: 37921, with 37920 class agreements

High spatial agreement is consistent with the same slide and a similar
SAM-H 40x pipeline. Remaining count and class differences cannot be
explained without the original reference command line. Agreement with
these files is not evidence of biological accuracy.

## Invalid contours

147 generated contours were Shapely-invalid because of ring
self-intersections. That is 0.39% of nuclei and 0.33% of total nuclear
area. The repository reference segmentation GeoJSON has 146 similar
invalid polygons. All 147 generated contours had positive area. The
original contours were left unchanged.

Two centroids lay 2 px from their contour, consistent with integer
rounding.

## Performance bottlenecks

Warmed stage throughputs on this host:

| Stage | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|
| cuCIM decode | 23.3 patches/s | 23.3 patches/s | 23.3 patches/s |
| GPU forward + AMP | 1.52 patches/s | 1.53 patches/s | 1.55 patches/s |
| One Ray postprocess actor | 1.47 patches/s | 1.36 patches/s | 1.31 patches/s |
| Full WSI loop | 0.86 patches/s | 0.87 patches/s | 0.91 patches/s |

Decode is much cheaper than GPU forward. Isolated GPU throughput is about
1.5 patches/s, while the full-slide loop is slower because each batch also
pays host transfer and Ray handoff. One postprocessing actor is close to
the GPU forward rate at batch 4 and slower at batch 16. Two actors were
used on this 20-core host after the working Ray scheduling fix capped the
upstream actor request. Those Phase 4A measurements used the earlier
scheduler implementation.

The largest single measured stage is GPU forward. Increasing batch size
from 4 to 16 barely changed isolated GPU throughput, which is consistent
with the small whole-slide runtime change.

## Recommended batch sizes

On this GB10 host, with this slide, checkpoint and AMP setting:

- Use `--batch_size 4` when unified-memory headroom is the priority.
- Use `--batch_size 16` when the goal is the fastest measured runtime and
  about 40 GB of unified memory can remain available.
- Use `--batch_size 8` as an intermediate setting if other GPU jobs need
  more memory than batch 16 leaves free.

These recommendations apply to the tested configuration only.

## Independent environment recreation

The documented ARM64 install was later repeated in a fresh environment
named `cellvit-repro` on the same GB10 host. The original `cellvit`
environment was left unchanged. Installation details are in
[INSTALL_ARM64.md](INSTALL_ARM64.md).

The recreation used the same example slide, SAM-H checkpoint, batch size
4, default PanNuke classifier, GeoJSON export and graph export as the
Phase 4A batch-4 run. That recreate also used the earlier working Ray
scheduler. The unmodified upstream scheduler was not used for that
whole-slide run:

| Check | Phase 4A batch 4 | Independent recreation |
|---|---|---|
| Nuclei | 37933 | 37933 |
| Connective / Inflammatory / Neoplastic | 34333 / 3563 / 37 | 34333 / 3563 / 37 |
| Detection JSON | identical | identical |
| Segmentation JSON | identical | identical |
| Graph embeddings | `(37933, 1280)` | bitwise identical |
| GeoJSON | UUID `id` fields only | UUID `id` fields only |
| Wall-clock runtime | 724.6 s | 725.8 s |
| Peak allocated / reserved memory | 11.56 / 19.96 GB | 11.56 / 19.96 GB |

Detection, classification, contours and embeddings therefore reproduced
exactly. GeoJSON differed only because each export writes new random
feature IDs. These results are one recreate and one inference run on one
machine. They are not a multi-host reproducibility study.

## Known limitations

- Each whole-slide batch size was measured once.
- Only one example slide, one checkpoint and one GB10 host were tested.
- GB10 uses unified memory; discrete-GPU VRAM behaviour was not measured.
- Microbenchmarks used a small warmed subset of patches, not the full
  slide.
- Invalid contours were counted and left unrepaired.
- Reference GeoJSON agreement is not a biological accuracy measurement.
- Training, other CellViT backbones, and non-SVS slides were not
  benchmarked.
- The independent environment recreation was performed on the same GB10
  host, not on a second physical machine.
- The published benchmarks required a working Ray scheduling fix. Users
  on CPU-constrained machines may need PR #47 until that fix is
  incorporated upstream.
