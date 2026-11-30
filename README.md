![MangaJaNai Colab](assets/banner.svg)

**Upscale manga and color illustrations on Google Colab (GPU or TorchTPU).**

- **GPU (`CUDA · FP16`):** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xH4KU/mangajanai-colab/blob/main/MangaJaNai_Colab_GPU.ipynb) · [MangaJaNai_Colab_GPU.ipynb](MangaJaNai_Colab_GPU.ipynb)
- **TPU (`TorchTPU · FP32 / BF16`):** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/0xH4KU/mangajanai-colab/blob/main/MangaJaNai_Colab_TPU.ipynb) · [MangaJaNai_Colab_TPU.ipynb](MangaJaNai_Colab_TPU.ipynb)

[![Tests](https://github.com/0xH4KU/mangajanai-colab/actions/workflows/tests.yml/badge.svg)](https://github.com/0xH4KU/mangajanai-colab/actions/workflows/tests.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-7654ef.svg)](LICENSE)

PDFs, EPUBs, CBZ/ZIP archives, and image folders go in. Lossless PNG pages in verified ZIPs come out. MangaJaNai handles grayscale pages; IllustrationJaNai handles color covers and pages, both at **2x** with resumable progress on Google Drive.

This is an independent community repository powered by models from [the-database](https://github.com/the-database/MangaJaNai).

## Choose a notebook

| Notebook | Runtime | Precision | Tiling & compilation |
| --- | --- | --- | --- |
| [MangaJaNai_Colab_GPU.ipynb](MangaJaNai_Colab_GPU.ipynb) | Colab GPU (`CUDA`) | `FP16` | Full page (`TILE_SIZE=0`) with automatic smaller-tile retries on VRAM OOM |
| [MangaJaNai_Colab_TPU.ipynb](MangaJaNai_Colab_TPU.ipynb) | Colab TPU (`v5e-1`, `v6e-1`+ via [TorchTPU](https://github.com/google-pytorch/torch_tpu); legacy `v2-8` is unsupported) | `FP32` default (`BF16` option) | Fixed padded tiles (`TILE_SIZE=512` → `576×576`) + `torch.compile(..., backend="tpu")` |

> **TPU notes:** `FP32` matches GPU quality and avoids `BF16` gradient/halftone banding; `BF16` reduces HBM usage when needed. Fixed padded tiles keep XLA shapes static across pages so each model compiles once on its first tile. If installing `torch_tpu` detects a pre-loaded PyTorch runtime, restart the Colab session once and rerun Steps 1–2.

## Get started

1. **Open the matching notebook in Colab.** Select **Runtime → Change runtime type → GPU** (or **TPU `v5e-1` / `v6e-1`** for the TPU notebook).
2. **Add your books to Drive.** The default input is `My Drive/Manga/input`. PDFs, EPUBs, CBZ/ZIP files, and image subfolders can share that folder.
3. **Settings — step 1.** Set separate input/output folders. Auto matches manga models to each page's input height. Optionally choose a preview book and page numbers.
4. **Compare — step 2.** This connects Drive, prepares the engine, and displays original/result pairs inside the notebook, with an overview and a detail crop at output pixel size. Formal outputs are untouched.
5. **Decide — step 3.** Inspect the comparisons, then type **YES** to process all books. Pressing Enter stops. **Run all** also waits for this answer; it never starts the batch automatically.

You can also download either `.ipynb` file and upload it through Colab's **File → Upload notebook** menu.

| Default | Value |
| --- | --- |
| Manga model | Auto, matching the full input page's height |
| Color model | V3denoise FDAT |
| Color routing | Auto; Grayscale and Color overrides are available |
| Preview | First book, pages 1, 2, 3; configurable with `PREVIEW_BOOK` and `PREVIEW_PAGES` |
| Processing | GPU: full page (`0`) with OOM tile fallback · TPU: fixed `512` padded tiles (`FP32`, compiled) |
| Progress | PNG checkpoints kept on Drive |

## Choose models

### Black-and-white manga

Set `MODEL_SELECTION` to **Auto**, or choose a fixed height. Model names describe their intended input height, not a quality ranking. Auto uses the nearest full-page height and chooses the smaller model at a midpoint, matching the [official GUI's ranges](https://github.com/the-database/MangaJaNaiConverterGui/blob/main/MangaJaNaiConverterGui/appstate2.json).

| Input height | Auto selection |
| --- | --- |
| ≤1250 | 1200p |
| 1251–1350 | 1300p |
| 1351–1450 | 1400p |
| 1451–1550 | 1500p |
| 1551–1760 | 1600p |
| 1761–1984 | 1920p |
| ≥1985 | 2048p |

Images are not resized to fit a model. Tile size does not affect model selection. An optional `MODEL_PATH` can point to the matching original official manga weight file in fixed-height mode; leave it empty for Auto. It does not override the color model.

### Color pages and illustrations

Set `ILLUSTRATION_SELECTION`. Auto detects color using channel differences, including small saturated regions, and the selected model preserves RGB throughout inference. Set `COLOR_MODE` to **Color** for spot-color books or **Grayscale** for tinted black-and-white scans. Overrides apply to the entire batch, so process books needing different overrides separately.

| Choice | Direction |
| --- | --- |
| **V3denoise FDAT** — default | Clean halftone noise |
| **V3detail FDAT** | Favor detail and texture |
| **V3denoise SPAN** | Denoise with the SPAN model for lightly degraded images |
| **V3detail SPAN** | Detail with the SPAN model for lightly degraded images |
| **Keep original** | Keep color pages at their input size |

[IllustrationJaNai V3](https://github.com/the-database/MangaJaNai/releases/tag/3.0.0) is an upstream prerelease. Compare detail and denoise on a representative cover. All four included color models load through Spandrel 0.4.2 and support FP16; no FDAT patch is required.

For faster color processing on lightly degraded sources, try a SPAN variant. Compare detail and denoise on the same cover before choosing.

After changing settings, rerun **steps 1–2**, inspect the new comparisons, then run step 3. The batch refuses a missing/failed preview, changed processing settings, or changed input inventory (paths, sizes, or modification times).

### Preview controls

- `PREVIEW_BOOK`: a book path relative to the input folder, such as `Book01.cbz` or `Series/Book02.pdf`. Empty selects the first book; `images` selects loose images.
- `PREVIEW_PAGES`: up to six page numbers separated by commas, such as `1,5,20`. Numbers follow natural reading order, starting at 1. PDF previews render only requested pages; loose-image previews copy only the selected files.
- Each comparison shows the detected/forced color mode, selected model, input/output sizes, and effective tile size. The detail crop favors a region with visible contrast; the original is enlarged with nearest-neighbor to match result pixels.
- Previews use temporary local files and leave formal PNG checkpoints, ZIPs, and completion records untouched. Models may still be downloaded to the shared cache. Preview pages are inferred again during the batch; tile calibration is reused.

## Results and resuming

```text
Manga/output/
├── books/
│   ├── Book01.pdf.2x.zip
│   ├── Book01.pdf.2x.zip.done.json
│   ├── Book02.cbz.2x.zip
│   └── images.2x.zip
├── pages/    # Resumable PNGs
└── models/   # Verified official weights
```

Each batch page is encoded locally and checkpointed to Drive. One background writer overlaps encoding/checkpoint transfers with GPU inference, with at most two pending writes. Every write must succeed before ZIP packing, completion records, or cleanup. ZIPs are packed directly from local PNGs, verified, uploaded, and verified again. Original inputs stay in place. Page fingerprints include input content, actual model weights, requested tile settings, and manual color overrides. Matching automatic grayscale checkpoints from earlier 1920p versions are reusable in fixed 1920p mode; changing the color model only recalculates affected color pages.

Reconnect to a GPU and the same Drive, keep your settings, and run **steps 1–3**, including a fresh preview and confirmation. Incomplete books resume from valid PNGs. Completed books verify the source, settings, and ZIP checksum before skipping rendering, inference, and repacking. Verification still reads the source and ZIP; it is not an instant metadata-only check. `.part` files never count as finished. Updated routing/settings invalidate old whole-book records, while compatible individual checkpoints can still be reused.

Keep each `.done.json` beside its ZIP on Drive. You only need the ZIP to read the book. A failed book is reported and other books continue. At the end, any failures are listed and an error is raised; successful books and prior complete versions are preserved.

### Storage and cleanup

`KEEP_PAGE_CHECKPOINTS=True` keeps resumable PNGs. Set it to `False` to remove only this tool's page PNGs after a ZIP has been verified and its completion record saved. Unfinished books retain progress. Inputs, model caches, and unrelated files are kept. If the ZIP is later lost after cleanup, that book must be upscaled again.

The Colab disk needs space for the current book's input, output PNGs, and ZIP. Drive stores both PNGs and ZIPs when checkpoints are kept. Upscaled PNGs can be substantially larger than source JPEGs.

## How processing works

| Stage | Behavior |
| --- | --- |
| Input | PDF/EPUB/archives are copied to the Colab disk; loose images retain their folder structure. |
| PDF rendering | Full visible pages preserve rotation, crop, text, and annotations. Scans covering ≥90% of a page use native pixel density; other pages render at 1920 pixels high. |
| EPUB extraction | Embedded raster images are read directly from DRM-free EPUBs in OPF spine reading order (prepending any unreferenced cover image and excluding XHTML/CSS/OPF clutter). |
| Inference | One active GPU model at a time. Smaller-tile fallbacks are remembered per model and image size; a large page does not force smaller pages to use tiny tiles. |
| Checkpoint | A bounded background writer encodes PNGs and synchronizes them to Drive. Existing matching PNGs are reused. |
| Output | Verified ZIP, then an atomic completion record. Optional checkpoint cleanup happens last. |

PDF and EPUB outputs use `00001.png` numbering in reading order. Archive image names add `.png` to avoid collisions between a JPG and PNG with the same stem. Metadata such as `ComicInfo.xml` is retained for CBZ/ZIP inputs. Loose images share `images.2x.zip` and keep their relative paths.

Per-book timings separate input preparation, PDF rendering, model loading, GPU inference, PNG encoding, Drive checkpoints, local ZIP packing/verification, and upload/verification. Background write times overlap inference, so stage times do not add up to wall-clock elapsed time. Measure on your assigned GPU before judging throughput.

### Model downloads

| First use | Download | Cached weights |
| --- | --- | --- |
| MangaJaNai V1 | ~433 MB | Seven 2x models, ~236 MB |
| IllustrationJaNai V3denoise | ~167 MB | Two 2x models, ~25 MB |
| IllustrationJaNai V3detail | ~319 MB | Two 2x models, ~25 MB |

Downloads come from official releases. Weight SHA-256 checksums are pinned; illustration packages are also checked. Only 2x weights are retained. Caches live in `OUTPUT_DIR/models` and persist across Colab sessions.

## Compatibility

- PDF, DRM-free EPUB, CBZ/ZIP, and single-frame **8-bit JPG/JPEG, PNG, WebP, BMP** inputs.
- Grayscale PNG output for manga; RGB PNG output for upscaled color pages.
- Transparent pixels are composited on white. Convert high-bit-depth grayscale images first, unlock encrypted PDFs, and remove EPUB DRM.
- Color detection is heuristic: tinted paper and tiny/low-saturation spot colors may need a manual override.
- Tiles use 32 pixels of context and may differ slightly from full-page inference.
- Composite/vector PDF pages default to 1920 pixels high; adjust `PDF_RENDER_HEIGHT` in the engine cell for more detail.
- 4x, CBR/RAR, and repacking output back into EPUB are outside this notebook's scope.

[Colab GPU availability and runtime limits vary](https://research.google.com/colaboratory/faq.html). Measure speed on your assigned runtime. PyTorch allocated/reserved VRAM is not the same metric as local system-memory usage.

## Development

The tests execute both the GPU and TPU notebook engine cells directly using synthetic images, EPUBs, and PDFs. They cover inline comparisons, explicit confirmation and stale-preview rejection, spot-color routing, RGB preservation, tile boundaries and size-specific fallback, fixed-shape TPU padding and compilation wiring, overlapping background writes, failed-book continuation, cache verification, resumable outputs, failed uploads, and cleanup boundaries. No GPU, TPU, Google account, or model downloads are needed.

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

An optional test compares tiled and full-page inference on a synthetic line/halftone image using a verified official weight file:

```sh
MANGAJANAI_TEST_MODEL=/path/to/official-model.pth python -m unittest discover -s tests -k official_model -v
```

It uses CPU FP32 and checks the mean and 99th-percentile pixel error; this is a regression check, not a quality score against a ground-truth manga page. Official manga and illustration weights have also been smoke-tested locally with small CPU FP16 inputs. Full Colab CUDA performance has not been benchmarked here.

## License and credits

Copyright © 2026 HAKU. Original project code is licensed under **AGPL-3.0-only**, alongside the AGPL-licensed PDF dependency. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

Model weights retain the upstream **CC BY-NC 4.0** terms. They are downloaded at runtime and are not bundled in this repository. The code license does not grant additional rights to the weights or your source artwork.

Thanks to [the-database](https://github.com/the-database/MangaJaNai) for MangaJaNai and IllustrationJaNai, [Spandrel](https://github.com/chaiNNer-org/spandrel) for architecture support, and [PyMuPDF](https://github.com/pymupdf/PyMuPDF) for PDF rendering.
