import contextlib
import base64
import io
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import nbformat
import numpy as np
import pymupdf
import torch
from PIL import Image, PngImagePlugin
from spandrel import SizeRequirements


REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_NOTEBOOK = REPO_ROOT / "MangaJaNai_Colab_GPU.ipynb"
TPU_NOTEBOOK = REPO_ROOT / "MangaJaNai_Colab_TPU.ipynb"
torch.set_num_threads(1)


class SmallModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, smooth=False):
        self.calls = 0
        self.smooth = smooth

    def __call__(self, tensor):
        self.calls += 1
        if self.smooth:
            kernel = torch.ones(3, 1, 3, 3) / 9
            tensor = torch.nn.functional.conv2d(tensor, kernel, padding=1, groups=3)
        return torch.nn.functional.interpolate(tensor, scale_factor=2, mode="nearest")


class TestPool:
    def __init__(self, namespace, model, requests):
        self.ns = namespace
        self.selection = namespace["MODEL_SELECTION"]
        self.illustration_selection = namespace["ILLUSTRATION_SELECTION"]
        self.model_path = namespace["MODEL_PATH"].strip()
        self.cache = Path(namespace["OUTPUT_DIR"]) / "models"
        if "PRECISION" in namespace:
            self.precision = namespace["PRECISION"]
        if "COMPILE_MODEL" in namespace:
            self.compile_model = namespace["COMPILE_MODEL"]
        self.model = model
        self.requests = requests

    def get(self, height):
        self.requests.append(height)
        return self.model


class TestDescriptor:
    scale = 2
    supports_half = True
    supports_bfloat16 = True
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self, size_requirements=None):
        self.size_requirements = size_requirements or SizeRequirements()
        self.model = SmallModel()
        self.to_calls = []

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return self

    def __call__(self, tensor):
        return self.model(tensor)

    half = cuda = eval


def image_bytes(value=80, size=(19, 27), color=False, format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB" if color else "L", size, value).save(stream, format=format)
    return stream.getvalue()


class SharedNotebookTests:
    NOTEBOOK = None
    INFER_LABEL = None
    EXPECTED_ACCELERATOR = None
    EXPECTED_DEFAULT_TILE = None

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.input = self.root / "input"
        self.output = self.root / "output"
        self.input.mkdir()
        notebook = json.loads(self.NOTEBOOK.read_text())
        self.ns = {"__name__": "notebook_tests"}
        for cell in notebook["cells"]:
            if cell["id"] in {"config", "functions"}:
                exec(cell["source"], self.ns)
        self.ns.update(INPUT_DIR=str(self.input), OUTPUT_DIR=str(self.output), MODEL_SELECTION="1920p")
        self.model = SmallModel()
        self.requests = []

    def patch_cache_clear(self):
        raise NotImplementedError

    def run_batch(self, limit=None):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.ns["run_batch"](TestPool(self.ns, self.model, self.requests), limit)
        self.last_output = output.getvalue()

    def run_preview(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()), \
                patch("IPython.display.display") as shown:
            self.ns["run_preview"](TestPool(self.ns, self.model, self.requests))
        self.last_output = output.getvalue()
        return shown.call_args_list

    def test_notebook_structure_and_python(self):
        notebook = nbformat.read(self.NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        self.assertEqual(notebook.metadata["accelerator"], self.EXPECTED_ACCELERATOR)
        self.assertEqual(notebook.metadata["colab"]["name"], self.NOTEBOOK.name)
        self.assertEqual(self.ns["TILE_SIZE"], self.EXPECTED_DEFAULT_TILE)
        for cell in notebook.cells:
            self.assertNotIn("banner.svg", cell.source)
            if cell.cell_type == "code":
                compile(cell.source, f"cell:{cell.id}", "exec")

    def test_nan_never_becomes_a_saved_black_page(self):
        model = Mock(device=torch.device("cpu"), dtype=torch.float32)
        model.side_effect = lambda tensor: torch.full(
            (1, 3, tensor.shape[2] * 2, tensor.shape[3] * 2), float("nan")
        )
        with self.assertRaises(FloatingPointError):
            self.ns["infer"](Image.new("RGB", (5, 7)), model, 0)

    def test_unsafe_archive_names_and_duplicates_are_rejected(self):
        for name in ("../escape.png", "/absolute.png", "C:\\escape.png", "a/../../x", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ns["safe_member"](name)
        self.assertEqual(self.ns["safe_member"]("chapter\\001.png"), "chapter/001.png")
        with ZipFile(self.input / "bad.cbz", "w") as archive:
            archive.writestr("../escape.png", image_bytes())
        with self.assertRaises(ValueError):
            self.run_batch()
        self.assertFalse((self.root / "escape.png").exists())
        (self.input / "bad.cbz").unlink()
        with ZipFile(self.input / "duplicate.cbz", "w") as archive:
            archive.writestr("chapter/001.png", image_bytes())
            archive.writestr("chapter\\001.png", image_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_batch()

    def test_archive_resume_metadata_color_and_name_collisions(self):
        source = self.input / "Book.cbz"
        with ZipFile(source, "w") as archive:
            archive.writestr("chapter/001.jpg", image_bytes(format="JPEG"))
            archive.writestr("chapter/001.png", image_bytes(value=120))
            archive.writestr("chapter/002.png", image_bytes((230, 30, 10), color=True))
            archive.writestr("ComicInfo.xml", "<ComicInfo><Title>Test</Title></ComicInfo>")
            archive.writestr("__MACOSX/._001.jpg", b"not a page")
        original = source.read_bytes()
        self.run_batch(limit=1)
        self.assertFalse((self.output / "books" / "Book.cbz.2x.zip").exists())
        self.assertEqual(self.model.calls, 1)
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        with ZipFile(self.output / "books" / "Book.cbz.2x.zip") as archive:
            self.assertEqual(set(archive.namelist()), {
                "chapter/001.jpg.png", "chapter/001.png.png", "chapter/002.png.png", "ComicInfo.xml"
            })
            self.assertEqual(archive.read("ComicInfo.xml"), b"<ComicInfo><Title>Test</Title></ComicInfo>")
            with Image.open(io.BytesIO(archive.read("chapter/001.jpg.png"))) as image:
                self.assertEqual(image.size, (38, 54))
                self.assertEqual(image.mode, "L")
            with Image.open(io.BytesIO(archive.read("chapter/002.png.png"))) as image:
                self.assertEqual(image.size, (38, 54))
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), (230, 30, 10))
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(source.read_bytes(), original)

    def test_changed_source_settings_corruption_and_partial_resume(self):
        source = self.input / "chapter" / "001.png"
        source.parent.mkdir()
        source.write_bytes(image_bytes())
        output = self.output / "pages" / "_images" / "chapter" / "001.png.png"
        output.parent.mkdir(parents=True)
        output.with_name(output.name + ".part").write_bytes(b"interrupted")
        self.run_batch()
        self.run_batch()
        self.assertEqual(self.model.calls, 1)
        source.write_bytes(image_bytes(value=160))
        self.run_batch()
        self.assertEqual(self.model.calls, 2)
        with Image.open(output) as image:
            self.assertEqual(image.getpixel((0, 0)), 160)
        self.ns["TILE_SIZE"] = 256 if self.ns["TILE_SIZE"] == 512 else 512
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        output.write_bytes(output.read_bytes()[:100])
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        self.ns["completion_path"](self.output / "books" / "images.2x.zip").unlink()
        self.run_batch()
        self.assertEqual(self.model.calls, 4)

    def test_failure_keeps_previous_complete_book(self):
        source = self.input / "Book.cbz"
        with ZipFile(source, "w") as archive:
            archive.writestr("001.png", image_bytes())
        self.run_batch()
        book = self.output / "books" / "Book.cbz.2x.zip"
        previous = book.read_bytes()
        with ZipFile(source, "w") as archive:
            archive.writestr("001.png", image_bytes())
            archive.writestr("002.png", b"broken image")
        with self.assertRaises(OSError):
            self.run_batch()
        self.assertEqual(book.read_bytes(), previous)

    def test_input_output_overlap_and_empty_input(self):
        with self.assertRaisesRegex(ValueError, "No "):
            self.run_batch()
        self.ns["OUTPUT_DIR"] = str(self.input / "results")
        with self.assertRaisesRegex(ValueError, "separate"):
            self.run_batch()
        self.ns["OUTPUT_DIR"] = str(self.root)
        with self.assertRaisesRegex(ValueError, "separate"):
            self.run_batch()

    def test_transparency_is_white_and_natural_page_order(self):
        stream = io.BytesIO()
        Image.new("RGBA", (3, 5), (0, 0, 0, 0)).save(stream, format="PNG")
        image = self.ns["read_page"](stream.getvalue())
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        self.assertFalse(self.ns["is_color"](image))
        self.assertEqual(sorted(["10.png", "2.png", "1.png"], key=self.ns["natural_key"]),
                         ["1.png", "2.png", "10.png"])
        self.assertEqual(self.ns["natural_key"]("²"), ["²"])

    def test_high_bit_depth_is_rejected_instead_of_clipped(self):
        stream = io.BytesIO()
        Image.fromarray(np.full((3, 5), 32768, dtype=np.uint16)).save(stream, format="PNG")
        with self.assertRaisesRegex(ValueError, "8-bit"):
            self.ns["read_page"](stream.getvalue())

    def test_pdf_native_pages_zip_resume_and_source_changes(self):
        source = self.input / "Book.pdf"
        with pymupdf.open() as document:
            for value, color in [(80, False), (120, False), ((230, 30, 10), True)]:
                page = document.new_page(width=200, height=300)
                page.insert_image(page.rect, stream=image_bytes(value, (100, 150), color))
            document.save(source)
        original = source.read_bytes()
        self.run_batch(limit=1)
        book = self.output / "books" / "Book.pdf.2x.zip"
        self.assertFalse(book.exists())
        self.assertEqual(self.model.calls, 1)
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        with ZipFile(book) as archive:
            self.assertEqual(archive.namelist(), ["00001.png", "00002.png", "00003.png"])
            with Image.open(io.BytesIO(archive.read("00001.png"))) as image:
                self.assertEqual(image.size, (200, 300))
            with Image.open(io.BytesIO(archive.read("00003.png"))) as image:
                self.assertEqual(image.size, (200, 300))
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((50, 75)), (230, 30, 10))
        with patch.dict(self.ns, pdf_page_bytes=Mock(side_effect=AssertionError("must skip rendering")),
                        pack_zip=Mock(side_effect=AssertionError("must skip packing"))):
            self.run_batch()
        self.assertEqual(self.model.calls, 3)
        self.assertEqual(source.read_bytes(), original)
        with pymupdf.open(source) as document:
            document[0].draw_rect(pymupdf.Rect(20, 20, 60, 60), color=(0, 0, 0), fill=(0, 0, 0))
            changed = document.tobytes()
        source.write_bytes(changed)
        self.run_batch()
        self.assertEqual(self.model.calls, 4)
        with ZipFile(book) as archive, Image.open(io.BytesIO(archive.read("00001.png"))) as image:
            self.assertEqual(image.getpixel((40, 40)), 0)

    def test_pdf_rotation_crop_and_annotations_are_preserved(self):
        pixels = np.full((150, 100), 180, dtype=np.uint8)
        pixels[:, :50] = 80
        pixels[75:, :] = 240
        image = Image.fromarray(pixels)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        with pymupdf.open() as document:
            page = document.new_page(width=200, height=300)
            page.insert_image(page.rect, stream=stream.getvalue())
            page.set_cropbox(pymupdf.Rect(40, 0, 200, 300))
            page.set_rotation(90)
            before = self.ns["pdf_page_bytes"](page)
            with Image.open(io.BytesIO(before)) as rendered:
                expected = image.crop((20, 0, 100, 150)).transpose(Image.Transpose.ROTATE_270)
                self.assertEqual(rendered.size, (150, 80))
                np.testing.assert_array_equal(np.asarray(rendered.convert("L")), np.asarray(expected))
            annotation = page.add_rect_annot(pymupdf.Rect(60, 60, 120, 120))
            annotation.set_colors(stroke=(0, 0, 0))
            annotation.set_border(width=8)
            annotation.update()
            page = document.reload_page(page)
            after = self.ns["pdf_page_bytes"](page)
            self.assertNotEqual(before, after)
            with Image.open(io.BytesIO(after)) as rendered:
                self.assertEqual(rendered.size, (150, 80))
                self.assertEqual(rendered.convert("L").getextrema()[0], 0)

    def test_pdf_vector_and_partial_image_page_uses_full_page_render(self):
        source = self.input / "Vector.pdf"
        with pymupdf.open() as document:
            page = document.new_page(width=100, height=150)
            page.insert_image(pymupdf.Rect(10, 100, 30, 130), stream=image_bytes(80, (100, 150)))
            page.insert_text((10, 20), "Text and graphics", fontsize=8)
            page.draw_rect(pymupdf.Rect(10, 30, 90, 80), color=(0, 0, 0), width=2)
            document.save(source)
        self.run_batch()
        with ZipFile(self.output / "books" / "Vector.pdf.2x.zip") as archive:
            with Image.open(io.BytesIO(archive.read("00001.png"))) as image:
                self.assertEqual(image.size, (2560, 3840))
                self.assertEqual(image.getextrema(), (0, 255))
                self.assertEqual(image.getpixel((500, 1400)), 255)

    def test_password_protected_pdf_fails_without_publishing_zip(self):
        source = self.input / "Locked.pdf"
        with pymupdf.open() as document:
            document.new_page()
            source.write_bytes(document.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner-fixture", user_pw="reader-fixture",
            ))
        with self.assertRaisesRegex(ValueError, "password"):
            self.run_batch()
        self.assertFalse((self.output / "books" / "Locked.pdf.2x.zip").exists())

    def test_epub_spine_order_cover_svg_resume_preview_and_clean_zip(self):
        source = self.input / "Book.epub"
        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles>'
            '<rootfile full-path="item/standard.opf" media-type="application/oebps-package+xml"/>'
            '</rootfiles>'
            '</container>'
        )
        encryption_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
            'xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
            '<enc:EncryptedData>'
            '<enc:EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>'
            '<enc:CipherData><enc:CipherReference URI="item/font/body.otf"/></enc:CipherData>'
            '</enc:EncryptedData>'
            '</encryption>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Test</dc:title></metadata>'
            '<manifest>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '<item id="p-cover" href="xhtml/p-cover.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="p-1" href="xhtml/p-001.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="p-2" href="xhtml/p-002.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="p-3" href="xhtml/p-003.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="img-cover" href="image/m_cover.jpg" media-type="image/jpeg" properties="cover-image"/>'
            '<item id="img-1" href="image/z_first.jpg" media-type="image/jpeg"/>'
            '<item id="img-2" href="image/a_second%20page.png" media-type="image/png"/>'
            '<item id="img-3" href="image/color_page.png" media-type="image/png"/>'
            '<item id="img-nav" href="image/nav_icon.png" media-type="image/png"/>'
            '<item id="css" href="style.css" media-type="text/css"/>'
            '</manifest>'
            '<spine>'
            '<itemref idref="nav"/>'
            '<itemref idref="p-cover"/>'
            '<itemref idref="p-1"/>'
            '<itemref idref="p-2"/>'
            '<itemref idref="p-3"/>'
            '</spine>'
            '</package>'
        )
        with ZipFile(source, "w") as archive:
            archive.writestr("mimetype", "application/epub+zip")
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr("META-INF/encryption.xml", encryption_xml)
            archive.writestr("item/standard.opf", opf_xml)
            archive.writestr("item/style.css", "body { margin: 0; }")
            archive.writestr("item/font/body.otf", b"obfuscated font bytes")
            archive.writestr("item/nav.xhtml", '<html><body><img src="image/nav_icon.png"/></body></html>')
            archive.writestr(
                "item/xhtml/p-cover.xhtml",
                '<html xmlns:xlink="http://www.w3.org/1999/xlink"><body>'
                '<svg><image xlink:href="../image/m_cover.jpg"/></svg></body></html>',
            )
            archive.writestr("item/xhtml/p-001.xhtml", '<html><body><img src="../image/z_first.jpg"></body></html>')
            archive.writestr(
                "item/xhtml/p-002.xhtml",
                '<html><body><svg><image href="../image/a_second%20page.png"/></svg></body></html>',
            )
            archive.writestr("item/xhtml/p-003.xhtml", '<html><body><img src="../image/color_page.png"/></body></html>')
            archive.writestr("item/image/m_cover.jpg", image_bytes(40, format="JPEG"))
            archive.writestr("item/image/z_first.jpg", image_bytes(100, format="JPEG"))
            archive.writestr("item/image/a_second page.png", image_bytes(160))
            archive.writestr("item/image/color_page.png", image_bytes((230, 30, 10), color=True))
            archive.writestr("item/image/nav_icon.png", image_bytes(220))
        original = source.read_bytes()

        self.run_batch(limit=1)
        book = self.output / "books" / "Book.epub.2x.zip"
        self.assertFalse(book.exists())
        self.assertTrue((self.output / "pages" / "_epubs" / "Book.epub" / "00001.png").is_file())
        self.assertEqual(self.model.calls, 1)

        self.run_batch()
        self.assertEqual(self.model.calls, 4)
        with ZipFile(book) as archive:
            self.assertEqual(archive.namelist(), ["00001.png", "00002.png", "00003.png", "00004.png"])
            with Image.open(io.BytesIO(archive.read("00001.png"))) as image:
                self.assertEqual(image.size, (38, 54))
                self.assertEqual(image.mode, "L")
                self.assertAlmostEqual(image.getpixel((0, 0)), 40, delta=2)
            with Image.open(io.BytesIO(archive.read("00002.png"))) as image:
                self.assertAlmostEqual(image.getpixel((0, 0)), 100, delta=2)
            with Image.open(io.BytesIO(archive.read("00003.png"))) as image:
                self.assertEqual(image.getpixel((0, 0)), 160)
            with Image.open(io.BytesIO(archive.read("00004.png"))) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), (230, 30, 10))

        self.run_batch()
        self.assertEqual(self.model.calls, 4)
        self.assertEqual(source.read_bytes(), original)

        self.ns.update(PREVIEW_BOOK="Book.epub", PREVIEW_PAGES="3")
        shown = self.run_preview()
        self.assertEqual(len(shown), 1)
        self.assertIn("Book.epub / 00003.png", shown[0].args[0].data)

    def test_epub_unreferenced_cover_epub2_meta_and_manifest_fallback(self):
        container_xml = (
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>'
        )
        # EPUB 2 cover not in spine + direct image itemref in spine
        source = self.input / "Direct.epub"
        opf_direct = (
            '<package version="2.0" xmlns="http://www.idpf.org/2007/opf">'
            '<metadata><meta name="cover" content="cover-id"/></metadata>'
            '<manifest>'
            '<item id="cover-id" href="images/cover.png" media-type="image/png"/>'
            '<item id="page1" href="images/001.png" media-type="image/png"/>'
            '</manifest>'
            '<spine><itemref idref="page1"/></spine>'
            '</package>'
        )
        with ZipFile(source, "w") as archive:
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr("OEBPS/content.opf", opf_direct)
            archive.writestr("OEBPS/images/cover.png", image_bytes(50))
            archive.writestr("OEBPS/images/001.png", image_bytes(180))

        # CSS-only spine wrapper falls back to manifest images with cover first
        fallback = self.input / "Fallback.epub"
        opf_fallback = (
            '<package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
            '<manifest>'
            '<item id="p1" href="p1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="img1" href="img1.png" media-type="image/png"/>'
            '<item id="cov" href="cov.png" media-type="image/png" properties="cover-image"/>'
            '</manifest>'
            '<spine><itemref idref="p1"/></spine>'
            '</package>'
        )
        with ZipFile(fallback, "w") as archive:
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr("OEBPS/content.opf", opf_fallback)
            archive.writestr("OEBPS/p1.xhtml", "<html><body><div class='bg'/></body></html>")
            archive.writestr("OEBPS/img1.png", image_bytes(200))
            archive.writestr("OEBPS/cov.png", image_bytes(70))

        self.run_batch()
        with ZipFile(self.output / "books" / "Direct.epub.2x.zip") as archive:
            self.assertEqual(archive.namelist(), ["00001.png", "00002.png"])
            with Image.open(io.BytesIO(archive.read("00001.png"))) as image:
                self.assertEqual(image.getpixel((0, 0)), 50)
            with Image.open(io.BytesIO(archive.read("00002.png"))) as image:
                self.assertEqual(image.getpixel((0, 0)), 180)
        with ZipFile(self.output / "books" / "Fallback.epub.2x.zip") as archive:
            self.assertEqual(archive.namelist(), ["00001.png", "00002.png"])
            with Image.open(io.BytesIO(archive.read("00001.png"))) as image:
                self.assertEqual(image.getpixel((0, 0)), 70)
            with Image.open(io.BytesIO(archive.read("00002.png"))) as image:
                self.assertEqual(image.getpixel((0, 0)), 200)

    def test_epub_drm_invalid_structure_and_unsafe_paths_are_rejected(self):
        container_xml = (
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="content.opf"/></rootfiles></container>'
        )
        opf_basic = (
            '<package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
            '<manifest><item id="img" href="001.png" media-type="image/png"/></manifest>'
            '<spine><itemref idref="img"/></spine></package>'
        )

        # 1. DRM-encrypted EPUB
        drm = self.input / "Locked.epub"
        with ZipFile(drm, "w") as archive:
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr(
                "META-INF/encryption.xml",
                '<encryption xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
                '<enc:EncryptedData>'
                '<enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>'
                '<enc:CipherData><enc:CipherReference URI="001.png"/></enc:CipherData>'
                '</enc:EncryptedData></encryption>',
            )
            archive.writestr("content.opf", opf_basic)
            archive.writestr("001.png", image_bytes())
        with self.assertRaisesRegex(ValueError, "DRM"):
            self.run_batch()
        self.assertFalse((self.output / "books" / "Locked.epub.2x.zip").exists())
        drm.unlink()

        # 2. Missing container.xml
        missing = self.input / "Broken.epub"
        with ZipFile(missing, "w") as archive:
            archive.writestr("001.png", image_bytes())
        with self.assertRaisesRegex(ValueError, "container.xml"):
            self.run_batch()
        missing.unlink()

        # 3. Text-only EPUB (no images)
        text_only = self.input / "Novel.epub"
        with ZipFile(text_only, "w") as archive:
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr(
                "content.opf",
                '<package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
                '<manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="c1"/></spine></package>',
            )
            archive.writestr("c1.xhtml", "<html><body><p>Text only</p></body></html>")
        with self.assertRaisesRegex(ValueError, "no supported images"):
            self.run_batch()
        text_only.unlink()

        # 4. Unsafe path traversal in OPF href
        unsafe = self.input / "Unsafe.epub"
        with ZipFile(unsafe, "w") as archive:
            archive.writestr("META-INF/container.xml", container_xml)
            archive.writestr(
                "content.opf",
                '<package version="3.0" xmlns="http://www.idpf.org/2007/opf">'
                '<manifest><item id="bad" href="../../escape.png" media-type="image/png"/></manifest>'
                '<spine><itemref idref="bad"/></spine></package>',
            )
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            self.run_batch()

    def test_image_folders_produce_zip_only_after_complete_run(self):
        (self.input / "001.png").write_bytes(image_bytes())
        chapter = self.input / "Book" / "chapter"
        chapter.mkdir(parents=True)
        (chapter / "002.png").write_bytes(image_bytes(120))
        book = self.output / "books" / "images.2x.zip"
        self.run_batch(limit=1)
        self.assertFalse(book.exists())
        self.run_batch()
        self.assertEqual(self.model.calls, 2)
        with ZipFile(book) as archive:
            self.assertEqual(archive.namelist(), ["001.png.png", "Book/chapter/002.png.png"])
        self.assertFalse(list(self.output.rglob("*.cbz")))

    def test_auto_model_boundaries_match_official_height_ranges(self):
        for actual, expected in [(1, 1200), (1250, 1200), (1251, 1300), (1350, 1300),
                                 (1351, 1400), (1450, 1400), (1451, 1500), (1550, 1500),
                                 (1551, 1600), (1760, 1600), (1761, 1920), (1984, 1920),
                                 (1985, 2048), (5000, 2048)]:
            with self.subTest(height=actual):
                self.assertEqual(self.ns["choose_model"]("Auto", actual), expected)
        self.assertEqual(self.ns["choose_model"]("1920p", 1300), 1920)

    def test_auto_selection_uses_full_image_height_and_manual_change_recomputes(self):
        self.ns.update(MODEL_SELECTION="Auto", TILE_SIZE=256)
        for index, height in enumerate((1260, 1580, 2010), 1):
            (self.input / f"{index}.png").write_bytes(image_bytes(size=(20, height)))
        self.run_batch()
        self.assertEqual(self.requests, [1300, 1600, 2048])
        first_calls = self.model.calls
        self.ns["MODEL_SELECTION"] = "1920p"
        self.run_batch()
        self.assertEqual(self.requests[-3:], [1920, 1920, 1920])
        self.assertGreater(self.model.calls, first_calls)

    def test_changed_zip_content_is_rebuilt_from_checkpoints(self):
        (self.input / "001.png").write_bytes(image_bytes())
        self.run_batch()
        book = self.output / "books" / "images.2x.zip"
        damaged = bytearray(book.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        book.write_bytes(damaged)
        pack = Mock(wraps=self.ns["pack_zip"])
        with patch.dict(self.ns, pack_zip=pack):
            self.run_batch()
        pack.assert_called_once()
        self.assertEqual(self.model.calls, 1)
        with ZipFile(book) as archive:
            self.assertIsNone(archive.testzip())

    def test_cleanup_only_after_verified_completion_preserves_other_files(self):
        source = self.input / "001.png"
        raw = image_bytes()
        source.write_bytes(raw)
        self.run_batch()
        pages = self.output / "pages" / "_images"
        note = pages / "note.txt"
        note.write_text("user note")
        untouched = pages / "unrelated.png"
        untouched.write_bytes(image_bytes(40))
        self.ns["KEEP_PAGE_CHECKPOINTS"] = False
        self.run_batch()
        self.assertFalse((pages / "001.png.png").exists())
        self.assertEqual(note.read_text(), "user note")
        self.assertTrue(untouched.is_file())
        self.assertEqual(source.read_bytes(), raw)
        self.assertEqual(self.model.calls, 1)
        self.run_batch()
        self.assertEqual(self.model.calls, 1)

    def test_bad_upload_preserves_previous_zip_and_checkpoint(self):
        source = self.input / "001.png"
        source.write_bytes(image_bytes())
        self.run_batch()
        book = self.output / "books" / "images.2x.zip"
        previous = book.read_bytes()
        source.write_bytes(image_bytes(160))
        self.ns["KEEP_PAGE_CHECKPOINTS"] = False
        real_copy = self.ns["shutil"].copyfile

        def corrupt_upload(src, dst, *args, **kwargs):
            result = real_copy(src, dst, *args, **kwargs)
            if Path(dst).name.endswith(".zip.part"):
                Path(dst).write_bytes(b"bad upload")
            return result

        with patch("shutil.copyfile", side_effect=corrupt_upload):
            with self.assertRaisesRegex(OSError, "upload verification"):
                self.run_batch()
        self.assertEqual(book.read_bytes(), previous)
        checkpoint = self.output / "pages" / "_images" / "001.png.png"
        self.assertTrue(checkpoint.is_file())
        with Image.open(checkpoint) as image:
            self.assertEqual(image.getpixel((0, 0)), 160)

    def test_model_package_is_verified_cached_and_active_model_reused(self):
        payloads = {1600: b"1600p fixture weights", 1920: b"1920p fixture weights"}
        specs = {height: (f"fixture_{height}.pth", self.ns["hashlib"].sha256(raw).hexdigest())
                 for height, raw in payloads.items()}
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            for height, raw in payloads.items():
                archive.writestr(specs[height][0], raw)
        download = Mock(return_value=io.BytesIO(stream.getvalue()))
        loader = Mock()
        loader.load_from_file.side_effect = lambda path: TestDescriptor()
        with patch.dict(self.ns, MODELS=specs, ImageModelDescriptor=TestDescriptor, ModelLoader=Mock(return_value=loader)), \
                patch("urllib.request.urlopen", download), self.patch_cache_clear(), \
                contextlib.redirect_stdout(io.StringIO()):
            pool = self.ns["ModelPool"]()
            first = pool.get(1920)
            self.assertIs(pool.get(1920), first)
            second = pool.get(1600)
            self.assertIsNot(first, second)
            self.assertEqual(pool.active, 1600)
            fresh_pool = self.ns["ModelPool"]()
            fresh_pool.get(1920)
        download.assert_called_once()
        self.assertEqual(loader.load_from_file.call_count, 3)
        for height, raw in payloads.items():
            self.assertEqual((self.output / "models" / specs[height][0]).read_bytes(), raw)

    def test_corrupt_model_is_rejected_before_loading(self):
        path = self.output / "models" / self.ns["MODELS"][1920][0]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"not verified weights")
        loader = Mock()
        with patch.dict(self.ns, ModelLoader=loader):
            with self.assertRaisesRegex(ValueError, "Model checksum"):
                self.ns["ModelPool"]().get(1920)
        loader.assert_not_called()

    def test_model_path_auto_conflict_and_stale_pool_are_rejected(self):
        self.ns.update(MODEL_SELECTION="Auto", MODEL_PATH="any.pth")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.ns["ModelPool"]()
        self.ns.update(MODEL_SELECTION="1920p", MODEL_PATH="")
        pool = TestPool(self.ns, self.model, self.requests)
        self.ns["MODEL_SELECTION"] = "1600p"
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.ns["run_batch"](pool)

    def test_zip_packing_reads_local_pages_and_reports_stage_times(self):
        (self.input / "001.png").write_bytes(image_bytes())
        real_pack = self.ns["pack_zip"]

        def check_local(book, pages, stats, archive=None):
            self.assertTrue(all(not page.is_relative_to(self.output) for page, _ in pages))
            self.assertTrue(all(page.is_file() for page, _ in pages))
            return real_pack(book, pages, stats, archive)

        with patch.dict(self.ns, pack_zip=check_local):
            self.run_batch()
        for label in ("PDF rendering", self.INFER_LABEL, "PNG encoding", "Drive checkpoints", "ZIP upload and verification"):
            self.assertIn(label, self.last_output)

    def test_small_trial_keeps_checkpoints_even_if_cleanup_is_enabled(self):
        self.ns["KEEP_PAGE_CHECKPOINTS"] = False
        (self.input / "001.png").write_bytes(image_bytes())
        self.run_batch(limit=3)
        checkpoint = self.output / "pages" / "_images" / "001.png.png"
        self.assertTrue(checkpoint.is_file())
        self.run_batch()
        self.assertFalse(checkpoint.exists())

    def test_invalid_completion_json_is_rebuilt_without_redoing_inference(self):
        (self.input / "001.png").write_bytes(image_bytes())
        self.run_batch()
        marker = self.ns["completion_path"](self.output / "books" / "images.2x.zip")
        for raw in ("null", "[]", "{}", "invalid json"):
            with self.subTest(marker=raw):
                marker.write_text(raw)
                self.run_batch()
                self.assertEqual(self.model.calls, 1)
                self.assertIsInstance(json.loads(marker.read_text()), dict)

    def test_cleanup_refuses_symlinks_and_parent_paths(self):
        source = self.input / "001.png"
        raw = image_bytes()
        source.write_bytes(raw)
        page_root = self.output / "pages" / "_images"
        page_root.mkdir(parents=True)
        (page_root / "link.png").symlink_to(source)
        for name in ("link.png", "../../../input/001.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ns["clean_checkpoints"](page_root, [name], self.output.resolve())
        self.assertEqual(source.read_bytes(), raw)

    def test_rgb_inference_preserves_channels_and_tiled_edges(self):
        pixels = np.random.default_rng(3).integers(0, 256, size=(67, 91, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        whole = self.ns["infer"](image, self.model, 0)
        tiled = self.ns["infer"](image, self.model, 16)
        self.assertEqual(tiled.mode, "RGB")
        expected = pixels.repeat(2, axis=0).repeat(2, axis=1)
        np.testing.assert_array_equal(np.asarray(whole), expected)
        np.testing.assert_array_equal(np.asarray(tiled), expected)

    def test_illustration_change_recomputes_color_only_and_keep_original_is_available(self):
        (self.input / "001.png").write_bytes(image_bytes())
        color_raw = image_bytes((220, 40, 10), color=True)
        (self.input / "002.png").write_bytes(color_raw)
        self.run_batch()
        self.assertEqual(self.requests, [1920, "V3denoise FDAT"])
        self.ns["ILLUSTRATION_SELECTION"] = "V3detail SPAN"
        self.run_batch()
        self.assertEqual(self.requests, [1920, "V3denoise FDAT", "V3detail SPAN"])
        self.assertEqual(self.model.calls, 3)
        self.ns["ILLUSTRATION_SELECTION"] = "Keep original"
        self.run_batch()
        self.assertEqual(self.model.calls, 3)
        with Image.open(self.output / "pages" / "_images" / "002.png.png") as image:
            self.assertEqual(image.size, (19, 27))
            self.assertEqual(image.getpixel((0, 0)), (220, 40, 10))

    def test_color_tile_fallback_does_not_limit_black_and_white_model(self):
        self.ns["TILE_SIZE"] = 0
        (self.input / "001.png").write_bytes(image_bytes((220, 40, 10), color=True))
        (self.input / "002.png").write_bytes(image_bytes())
        (self.input / "003.png").write_bytes(image_bytes((180, 30, 10), color=True))
        attempts = []

        def downshift(image, model, tile):
            attempts.append((image.mode, tile))
            size = (image.width * 2, image.height * 2)
            return image.resize(size), 256 if image.mode == "RGB" else tile

        with patch.dict(self.ns, upscale=downshift):
            self.run_batch()
        self.assertEqual(attempts, [("RGB", 0), ("L", 0), ("RGB", 256)])

    def test_illustration_package_is_verified_and_caches_only_two_2x_models(self):
        self.ns["ILLUSTRATION_SELECTION"] = "V3detail FDAT"
        payloads = {"V3detail FDAT": b"color FDAT fixture", "V3detail SPAN": b"color SPAN fixture"}
        specs = {key: (key.replace(" ", "_") + ".safetensors", self.ns["hashlib"].sha256(raw).hexdigest(), "detail")
                 for key, raw in payloads.items()}
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            for key, raw in payloads.items():
                archive.writestr(specs[key][0], raw)
            archive.writestr("unused_4x.safetensors", b"unused weights")
        package = stream.getvalue()
        packages = {"detail": ("https://fixture.invalid/detail.zip", self.ns["hashlib"].sha256(package).hexdigest())}
        loader = Mock()
        loader.load_from_file.side_effect = lambda path: TestDescriptor()
        download = Mock(return_value=io.BytesIO(package))
        with patch.dict(self.ns, ILLUSTRATION_MODELS=specs, ILLUSTRATION_PACKAGES=packages,
                        ImageModelDescriptor=TestDescriptor, ModelLoader=Mock(return_value=loader)), \
                patch("urllib.request.urlopen", download), self.patch_cache_clear(), \
                contextlib.redirect_stdout(io.StringIO()):
            pool = self.ns["ModelPool"]()
            pool.get("V3detail FDAT")
            pool.get("V3detail SPAN")
        download.assert_called_once()
        self.assertEqual({p.name for p in (self.output / "models").iterdir()}, {s[0] for s in specs.values()})
        (self.output / "models" / specs["V3detail FDAT"][0]).unlink()
        bad_packages = {"detail": (packages["detail"][0], "0" * 64)}
        reject_loader = Mock()
        with patch.dict(self.ns, ILLUSTRATION_MODELS=specs, ILLUSTRATION_PACKAGES=bad_packages, ModelLoader=reject_loader), \
                patch("urllib.request.urlopen", return_value=io.BytesIO(package)), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "package checksum"):
                self.ns["ModelPool"]().get("V3detail FDAT")
        reject_loader.assert_not_called()

    def test_black_model_path_does_not_override_illustration_model(self):
        black = self.input / "black.pth"
        black.write_bytes(b"black fixture")
        color_name, _, variant = self.ns["ILLUSTRATION_MODELS"]["V3denoise FDAT"]
        color = self.output / "models" / color_name
        color.parent.mkdir(parents=True)
        color.write_bytes(b"color fixture")
        self.ns["MODEL_PATH"] = str(black)
        manga = {1920: ("black.pth", self.ns["file_hash"](black))}
        illustration = {"V3denoise FDAT": (color_name, self.ns["file_hash"](color), variant)}
        loader = Mock()
        loader.load_from_file.return_value = TestDescriptor()
        with patch.dict(self.ns, MODELS=manga, ILLUSTRATION_MODELS=illustration,
                        ImageModelDescriptor=TestDescriptor, ModelLoader=Mock(return_value=loader)), \
                self.patch_cache_clear(), contextlib.redirect_stdout(io.StringIO()):
            self.ns["ModelPool"]().get("V3denoise FDAT")
        loader.load_from_file.assert_called_once_with(color)

    def test_illustration_selection_change_requires_pool_refresh(self):
        pool = TestPool(self.ns, self.model, self.requests)
        self.ns["ILLUSTRATION_SELECTION"] = "V3detail SPAN"
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.ns["run_batch"](pool)

    def test_spot_color_is_preserved_and_manual_modes_invalidate_cached_results(self):
        image = Image.new("RGB", (256, 256), (180, 180, 180))
        image.paste((220, 40, 10), (0, 0, 16, 16))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        (self.input / "spot.png").write_bytes(stream.getvalue())
        self.assertTrue(self.ns["is_color"](image))
        self.ns["COLOR_MODE"] = "Grayscale"
        self.assertFalse(self.ns["is_color"](Image.new("RGB", (32, 32), (240, 225, 200))))
        self.run_batch()
        output = self.output / "pages" / "_images" / "spot.png.png"
        with Image.open(output) as saved:
            self.assertEqual(saved.mode, "L")
        self.ns["COLOR_MODE"] = "Auto"
        self.run_batch()
        self.assertEqual(self.model.calls, 2)
        with Image.open(output) as saved:
            self.assertEqual(saved.mode, "RGB")
            self.assertEqual(saved.getpixel((0, 0)), (220, 40, 10))
        self.ns["COLOR_MODE"] = "Color"
        self.assertTrue(self.ns["is_color"](Image.new("RGB", (32, 32), (180, 180, 180))))
        self.run_batch()
        self.assertEqual(self.model.calls, 3)

    def test_preview_selects_pages_displays_comparisons_and_preserves_formal_outputs(self):
        source = self.input / "Book.cbz"
        with ZipFile(source, "w") as archive:
            for index in range(1, 4):
                archive.writestr(f"{index}.png", image_bytes(index * 50))
        self.run_batch()
        previous = {path.relative_to(self.output): path.read_bytes()
                    for path in self.output.rglob("*") if path.is_file()}
        self.ns.update(PREVIEW_BOOK="Book.cbz", PREVIEW_PAGES="2")
        shown = self.run_preview()
        self.assertEqual(len(shown), 1)
        html = shown[0].args[0].data
        self.assertIn("Book.cbz / 2.png.png", html)
        self.assertIn("Original", html)
        self.assertIn("Result", html)
        self.assertIn("Detail at output pixel size", html)
        self.assertEqual({path.relative_to(self.output): path.read_bytes()
                          for path in self.output.rglob("*") if path.is_file()}, previous)
        self.assertIsNotNone(self.ns["_preview_state"])

    def test_preview_does_not_create_checkpoints_or_render_unselected_pdf_pages(self):
        source = self.input / "Book.pdf"
        with pymupdf.open() as document:
            for value in (80, 120, 160):
                page = document.new_page(width=200, height=300)
                page.insert_image(page.rect, stream=image_bytes(value, (100, 150)))
            document.save(source)
        self.ns["PREVIEW_PAGES"] = "3"
        render = Mock(wraps=self.ns["pdf_page_bytes"])
        with patch.dict(self.ns, pdf_page_bytes=render):
            shown = self.run_preview()
        render.assert_called_once()
        self.assertEqual(len(shown), 1)
        self.assertIn("00003.png", shown[0].args[0].data)
        self.assertFalse(self.output.exists())

    def test_loose_image_preview_copies_only_requested_pages(self):
        for index in range(1, 4):
            (self.input / f"{index}.png").write_bytes(image_bytes(index * 50))
        self.ns.update(PREVIEW_BOOK="images", PREVIEW_PAGES="3")
        prepare = Mock(wraps=self.ns["prepare_book"])
        with patch.dict(self.ns, prepare_book=prepare):
            shown = self.run_preview()
        self.assertEqual(prepare.call_args.args[0], [(self.input / "3.png").resolve()])
        self.assertEqual(len(shown), 1)
        self.assertIn("3.png.png", shown[0].args[0].data)
        self.assertFalse(self.output.exists())

    def test_failed_preview_clears_previous_permission_to_batch(self):
        (self.input / "001.png").write_bytes(image_bytes())
        self.run_preview()
        for pages in ("0", "abc", "1,", "1,2,3,4,5,6,7", "999"):
            self.ns["PREVIEW_PAGES"] = pages
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                self.run_preview()
            self.assertIsNone(self.ns["_preview_state"])

    def test_confirmation_is_required_and_cancel_does_not_start_batch(self):
        (self.input / "001.png").write_bytes(image_bytes())
        batch = Mock()
        with patch.dict(self.ns, run_batch=batch), patch("builtins.input") as answer:
            with self.assertRaisesRegex(ValueError, "preview"):
                self.ns["confirm_batch"]()
            answer.assert_not_called()
            self.run_preview()
            answer.return_value = ""
            with contextlib.redirect_stdout(io.StringIO()):
                self.ns["confirm_batch"]()
            batch.assert_not_called()
            answer.return_value = " YES "
            self.ns["confirm_batch"]()
            batch.assert_called_once()
            self.assertIs(batch.call_args.args[0], self.ns["_preview_state"]["pool"])

    def test_changed_settings_or_input_require_another_preview(self):
        source = self.input / "001.png"
        source.write_bytes(image_bytes())
        self.run_preview()
        with patch("builtins.input", return_value="YES") as answer:
            for key, value in (("TILE_SIZE", 256), ("COLOR_MODE", "Color"),
                               ("ILLUSTRATION_SELECTION", "V3detail SPAN"), ("PREVIEW_PAGES", "1")):
                previous = self.ns[key]
                self.ns[key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "preview"):
                    self.ns["confirm_batch"]()
                self.ns[key] = previous
            source.write_bytes(image_bytes(size=(20, 30)))
            with self.assertRaisesRegex(ValueError, "Input files changed"):
                self.ns["confirm_batch"]()
            answer.assert_not_called()

    def test_settings_changed_while_confirmation_is_open_cannot_start_batch(self):
        (self.input / "001.png").write_bytes(image_bytes())
        self.run_preview()

        def change_settings(_prompt):
            self.ns["COLOR_MODE"] = "Color"
            return "YES"

        with patch("builtins.input", side_effect=change_settings), patch.dict(self.ns, run_batch=Mock()):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.ns["confirm_batch"]()
            self.ns["run_batch"].assert_not_called()

    def test_comparison_escapes_filenames_and_aligns_detail_pixels(self):
        pixels = np.random.default_rng(7).integers(0, 256, (67, 91, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        result = image.resize((182, 134), Image.Resampling.NEAREST)
        html = self.ns["comparison_html"](image, result, '<script>bad</script>', '"<model>"')
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        pictures = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
        self.assertEqual(len(pictures), 4)
        with Image.open(io.BytesIO(base64.b64decode(pictures[2]))) as original_detail, \
                Image.open(io.BytesIO(base64.b64decode(pictures[3]))) as result_detail:
            self.assertEqual(original_detail.size, result_detail.size)
            np.testing.assert_array_equal(np.asarray(original_detail), np.asarray(result_detail))

    def test_background_writes_overlap_inference_and_finish_before_packing(self):
        for index in range(5):
            (self.input / f"{index}.png").write_bytes(image_bytes(index * 40))
        saving = threading.Event()
        second_inference = threading.Event()
        real_save, real_upscale = self.ns["save_page"], self.ns["upscale"]
        saved = []

        def slow_save(result, output, local_output, signature):
            if output.name == "0.png.png":
                saving.set()
                if not second_inference.wait(5):
                    raise AssertionError("Inference waited for Drive before starting the second page")
            times = real_save(result, output, local_output, signature)
            saved.append(output.name)
            return times

        def infer_next(image, model, tile):
            if model.calls == 1:
                self.assertTrue(saving.wait(5))
                second_inference.set()
            return real_upscale(image, model, tile)

        real_pack = self.ns["pack_zip"]

        def pack_after_writes(*args, **kwargs):
            self.assertEqual(len(saved), 5)
            return real_pack(*args, **kwargs)

        with patch.dict(self.ns, save_page=slow_save, upscale=infer_next, pack_zip=pack_after_writes):
            self.run_batch()
        self.assertTrue((self.output / "books" / "images.2x.zip.done.json").is_file())

    def test_failed_page_write_preserves_previous_book_and_other_books_continue(self):
        for title in ("A", "B"):
            with ZipFile(self.input / f"{title}.cbz", "w") as archive:
                archive.writestr("001.png", image_bytes())
        self.run_batch()
        book = self.output / "books" / "A.cbz.2x.zip"
        marker = self.ns["completion_path"](book)
        previous, previous_marker = book.read_bytes(), marker.read_bytes()
        for title in ("A", "B"):
            with ZipFile(self.input / f"{title}.cbz", "w") as archive:
                archive.writestr("001.png", image_bytes(160))
        real_save = self.ns["save_page"]

        def fail_one(result, output, local_output, signature):
            if "A.cbz" in output.parts:
                raise OSError("checkpoint write failed")
            return real_save(result, output, local_output, signature)

        with patch.dict(self.ns, save_page=fail_one), self.assertRaisesRegex(OSError, "checkpoint write failed"):
            self.run_batch()
        self.assertEqual(book.read_bytes(), previous)
        self.assertEqual(marker.read_bytes(), previous_marker)
        with ZipFile(self.output / "books" / "B.cbz.2x.zip") as archive, \
                Image.open(io.BytesIO(archive.read("001.png.png"))) as image:
            self.assertEqual(image.getpixel((0, 0)), 160)

    def test_large_page_tile_fallback_does_not_slow_smaller_pages(self):
        self.ns["TILE_SIZE"] = 0
        for index, size in enumerate(((100, 200), (50, 100), (100, 200)), 1):
            (self.input / f"{index}.png").write_bytes(image_bytes(size=size))
        attempts = []

        def downshift(image, model, tile):
            attempts.append((image.size, tile))
            return image.resize((image.width * 2, image.height * 2)), 128 if image.height == 200 else tile

        with patch.dict(self.ns, upscale=downshift):
            self.run_batch()
        self.assertEqual(attempts, [((100, 200), 0), ((50, 100), 0), ((100, 200), 128)])

    @unittest.skipUnless(os.environ.get("MANGAJANAI_TEST_MODEL"), "Set MANGAJANAI_TEST_MODEL to verified official weights for the optional CPU quality check")
    def test_official_model_tiled_output_stays_close_to_full_page(self):
        path = Path(os.environ["MANGAJANAI_TEST_MODEL"])
        manga_hashes = {sha for _, sha in self.ns["MODELS"].values()}
        color_hashes = {sha for _, sha, _ in self.ns["ILLUSTRATION_MODELS"].values()}
        sha = self.ns["file_hash"](path)
        self.assertIn(sha, manga_hashes | color_hashes)
        model = self.ns["ModelLoader"]().load_from_file(path).eval().float()
        pixels = np.full((128, 96, 3), 255, dtype=np.uint8)
        pixels[8:120:4, 8:88:4] = (80, 80, 80)
        pixels[20:24, 8:88] = 0
        pixels[8:120, 45:47] = 0
        image = Image.fromarray(pixels)
        if sha in manga_hashes:
            image = image.convert("L")
        whole = self.ns["infer"](image, model, 0)
        tiled = self.ns["infer"](image, model, 32)
        self.assertEqual(tiled.size, whole.size)
        self.assertEqual(tiled.mode, whole.mode)
        error = np.abs(np.asarray(whole).astype(np.int16) - np.asarray(tiled).astype(np.int16))
        self.assertLess(float(error.mean()), 2.0)
        self.assertLess(float(np.percentile(error, 99)), 8.0)


class GPUNotebookTests(SharedNotebookTests, unittest.TestCase):
    NOTEBOOK = GPU_NOTEBOOK
    INFER_LABEL = "GPU inference"
    EXPECTED_ACCELERATOR = "GPU"
    EXPECTED_DEFAULT_TILE = 0

    def patch_cache_clear(self):
        return patch("torch.cuda.empty_cache")

    def test_tiles_match_whole_page_at_odd_edges(self):
        pixels = np.random.default_rng(1).integers(0, 256, size=(73, 91), dtype=np.uint8)
        image = Image.fromarray(pixels).convert("RGB")
        model = SmallModel(smooth=True)
        whole = self.ns["infer"](image, model, 0)
        tiled = self.ns["infer"](image, model, 16)
        self.assertEqual(tiled.size, (182, 146))
        np.testing.assert_array_equal(np.asarray(whole), np.asarray(tiled))

    def test_oom_retries_then_stops_at_minimum(self):
        sizes = []

        def run(image, model, tile):
            sizes.append(tile)
            if tile != 128:
                raise torch.cuda.OutOfMemoryError("test")
            return image

        image = Image.new("RGB", (3, 3))
        with patch.dict(self.ns, infer=run), patch("torch.cuda.empty_cache"), contextlib.redirect_stdout(io.StringIO()):
            result, tile = self.ns["upscale"](image, self.model, 0)
        self.assertIs(result, image)
        self.assertEqual(sizes, [0, 512, 256, 128])
        self.assertEqual(tile, 128)
        with patch.dict(self.ns, infer=Mock(side_effect=torch.cuda.OutOfMemoryError("test"))):
            with self.assertRaisesRegex(RuntimeError, "128"):
                self.ns["upscale"](image, self.model, 128)

    def test_legacy_1920p_checkpoint_is_reused(self):
        raw = image_bytes()
        (self.input / "001.png").write_bytes(raw)
        output = self.output / "pages" / "_images" / "001.png.png"
        output.parent.mkdir(parents=True)
        original_settings = json.dumps({"version": 1, "model": self.ns["MODELS"][1920][1], "tile": 0, "pad": 32})
        signature = self.ns["hashlib"].sha256(original_settings.encode() + raw).hexdigest()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("mangajanai_signature", signature)
        Image.new("L", (38, 54), 80).save(output, pnginfo=metadata)
        self.run_batch()
        self.assertEqual(self.model.calls, 0)
        self.assertTrue((self.output / "books" / "images.2x.zip").is_file())


class TPUNotebookTests(SharedNotebookTests, unittest.TestCase):
    NOTEBOOK = TPU_NOTEBOOK
    INFER_LABEL = "TPU inference"
    EXPECTED_ACCELERATOR = "TPU"
    EXPECTED_DEFAULT_TILE = 512

    def patch_cache_clear(self):
        return patch.dict(self.ns, empty_accelerator_cache=Mock())

    def test_tpu_defaults_and_no_forbidden_apis(self):
        self.assertEqual(self.ns["PRECISION"], "FP32")
        self.assertIs(self.ns["COMPILE_MODEL"], True)
        self.assertEqual(self.ns["TILE_SIZE"], 512)
        notebook = json.loads(self.NOTEBOOK.read_text())
        functions_src = next(cell["source"] for cell in notebook["cells"] if cell["id"] == "functions")
        for forbidden in (
            "torch.cuda",
            "torch.tpu.is_available",
            "torch.tpu.synchronize",
            "torch.tpu.device_count",
            "torch.tpu.current_device",
        ):
            self.assertNotIn(forbidden, functions_src)

    def test_fixed_shape_padded_tiles_stay_static_and_match_interior(self):
        pad = self.ns["PAD"]
        tile = 16
        expected_side = tile + 2 * pad

        for size in ((73, 91), (11, 13)):
            with self.subTest(size=size):
                pixels = np.random.default_rng(11).integers(0, 256, size=(size[0], size[1], 3), dtype=np.uint8)
                image = Image.fromarray(pixels)
                seen_shapes = []

                class RecordingModel(SmallModel):
                    def __call__(self, tensor):
                        self.calls += 1
                        assert tensor.is_contiguous()
                        seen_shapes.append(tuple(tensor.shape))
                        if self.smooth:
                            kernel = torch.ones(3, 1, 3, 3) / 9
                            tensor = torch.nn.functional.conv2d(tensor, kernel, padding=1, groups=3)
                        return torch.nn.functional.interpolate(tensor, scale_factor=2, mode="nearest")

                tiled_exact = self.ns["infer"](image, RecordingModel(smooth=False), tile)
                self.assertTrue(seen_shapes)
                self.assertEqual(set(seen_shapes), {(1, 3, expected_side, expected_side)})
                expected_exact = pixels.repeat(2, axis=0).repeat(2, axis=1)
                np.testing.assert_array_equal(np.asarray(tiled_exact), expected_exact)

                seen_shapes.clear()
                smooth_whole = self.ns["infer"](image, SmallModel(smooth=True), 0)
                smooth_tiled = self.ns["infer"](image, RecordingModel(smooth=True), tile)
                self.assertEqual(set(seen_shapes), {(1, 3, expected_side, expected_side)})
                self.assertEqual(smooth_tiled.size, smooth_whole.size)
                np.testing.assert_array_equal(
                    np.asarray(smooth_tiled)[2:-2, 2:-2],
                    np.asarray(smooth_whole)[2:-2, 2:-2],
                )

    def test_tpu_oom_retries_for_torch_oom_and_pjrt_runtime_error(self):
        sizes = []

        def run_torch_oom(image, model, tile):
            sizes.append(tile)
            if tile != 128:
                raise torch.OutOfMemoryError("HBM exhausted")
            return image

        image = Image.new("RGB", (3, 3))
        with patch.dict(self.ns, infer=run_torch_oom, empty_accelerator_cache=Mock()), \
                contextlib.redirect_stdout(io.StringIO()):
            result, tile = self.ns["upscale"](image, self.model, 0)
        self.assertIs(result, image)
        self.assertEqual(sizes, [0, 512, 256, 128])
        self.assertEqual(tile, 128)

        pjrt_sizes = []

        def run_pjrt_oom(image, model, tile):
            pjrt_sizes.append(tile)
            if tile != 128:
                raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while allocating TPU buffer")
            return image

        with patch.dict(self.ns, infer=run_pjrt_oom, empty_accelerator_cache=Mock()), \
                contextlib.redirect_stdout(io.StringIO()):
            result, tile = self.ns["upscale"](image, self.model, 512)
        self.assertIs(result, image)
        self.assertEqual(pjrt_sizes, [512, 256, 128])
        self.assertEqual(tile, 128)

        with patch.dict(self.ns, infer=Mock(side_effect=RuntimeError("RESOURCE_EXHAUSTED: Out of memory"))), \
                self.assertRaisesRegex(RuntimeError, "BF16"):
            self.ns["upscale"](image, self.model, 128)

    def test_tpu_precision_bf16_validation_and_checkpoint_invalidation(self):
        weights = self.output / "models" / self.ns["MODELS"][1920][0]
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"verified weights")
        specs = {1920: (weights.name, self.ns["file_hash"](weights))}

        desc_fp32 = TestDescriptor()
        loader = Mock()
        loader.load_from_file.return_value = desc_fp32
        with patch.dict(self.ns, MODELS=specs, ImageModelDescriptor=TestDescriptor, ModelLoader=Mock(return_value=loader)), \
                self.patch_cache_clear(), contextlib.redirect_stdout(io.StringIO()):
            self.ns["PRECISION"] = "FP32"
            pool_fp32 = self.ns["ModelPool"]()
            pool_fp32.get(1920)
            self.assertEqual(desc_fp32.to_calls[-1][1]["dtype"], torch.float32)

            desc_bf16 = TestDescriptor()
            loader.load_from_file.return_value = desc_bf16
            self.ns["PRECISION"] = "BF16"
            pool_bf16 = self.ns["ModelPool"]()
            pool_bf16.get(1920)
            self.assertEqual(desc_bf16.to_calls[-1][1]["dtype"], torch.bfloat16)

            no_bf16 = TestDescriptor()
            no_bf16.supports_bfloat16 = False
            loader.load_from_file.return_value = no_bf16
            with self.assertRaisesRegex(ValueError, "BF16"):
                self.ns["ModelPool"]().get(1920)

        self.ns["PRECISION"] = "FP16"
        with self.assertRaisesRegex(ValueError, "PRECISION"):
            self.ns["ModelPool"]()
        self.ns["PRECISION"] = "FP32"

        pool = TestPool(self.ns, self.model, self.requests)
        self.ns["PRECISION"] = "BF16"
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.ns["run_batch"](pool)
        self.ns["PRECISION"] = "FP32"
        self.ns["COMPILE_MODEL"] = False
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.ns["run_batch"](pool)
        self.ns["COMPILE_MODEL"] = True

        (self.input / "001.png").write_bytes(image_bytes())
        self.run_batch()
        self.assertEqual(self.model.calls, 1)
        self.ns["PRECISION"] = "BF16"
        self.run_batch()
        self.assertEqual(self.model.calls, 2)

    def test_compiled_model_uses_tpu_backend_and_handles_size_requirements(self):
        desc = TestDescriptor(SizeRequirements(multiple_of=8))
        desc.device = Mock(type="tpu")
        compiled_inputs = []

        def fake_compile(fn, backend=None):
            self.assertEqual(backend, "tpu")

            def runner(x):
                compiled_inputs.append(tuple(x.shape))
                self.assertTrue(x.is_contiguous())
                return fn(x)

            return runner

        with patch("torch.compile", side_effect=fake_compile) as compile_mock:
            compiled = self.ns["CompiledModel"](desc, compile_model=True)
            compile_mock.assert_called_once()
            out = compiled(torch.ones(1, 3, 5, 7))
            self.assertEqual(compiled_inputs, [(1, 3, 8, 8)])
            self.assertEqual(tuple(out.shape), (1, 3, 10, 14))

            compile_mock.reset_mock()
            eager = self.ns["CompiledModel"](desc, compile_model=False)
            compile_mock.assert_not_called()
            desc.device = torch.device("cpu")
            out_eager = eager(torch.ones(1, 3, 5, 7))
            self.assertEqual(tuple(out_eager.shape), (1, 3, 10, 14))


if __name__ == "__main__":
    unittest.main()
