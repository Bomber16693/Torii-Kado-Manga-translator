from __future__ import annotations

import ctypes
import ctypes.util
import io
import os
import shutil
import subprocess

from .windows_process import hidden_subprocess_kwargs
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

import fitz
from PIL import Image, ImageOps

from .models import natural_key

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ZIP_EXTENSIONS = {".zip", ".cbz"}
RAR_EXTENSIONS = {".rar", ".cbr"}
ARCHIVE_EXTENSIONS = ZIP_EXTENSIONS | RAR_EXTENSIONS
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | ARCHIVE_EXTENSIONS | {".pdf"}

ProgressCallback = Callable[[int, int, str], None]


def is_supported_source(path: Path) -> bool:
    return path.is_dir() or (path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)


def iter_supported_files(source: Path) -> list[Path]:
    """Return supported files in deterministic manga reading order.

    ``source`` may be a folder or a single image/PDF/archive. Direct-file import
    matters for ordinary downloaded manga volumes, which are commonly supplied as
    CBZ, CBR, ZIP, RAR or PDF files rather than unpacked folders.
    """

    source = source.expanduser()
    if source.is_file():
        return [source] if source.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if not source.is_dir():
        return []
    files = [path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files, key=lambda path: natural_key(path.relative_to(source).as_posix()))


def _safe_relative_name(raw: str) -> Path | None:
    value = raw.replace("\\", "/").strip().strip("\x00")
    if not value:
        return None
    pure = PurePosixPath(value)
    # Reject absolute paths, drive-letter paths and traversal before any extractor
    # is allowed to write into the temporary project workspace.
    if pure.is_absolute() or (len(value) >= 2 and value[1] == ":") or ".." in pure.parts:
        return None
    parts = [part for part in pure.parts if part not in {"", "."}]
    if not parts:
        return None
    return Path(*parts)


def safe_extract_zip(source: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    root = destination.resolve()
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = _safe_relative_name(info.filename)
            if relative is None:
                continue
            target = (destination / relative).resolve()
            if target == root or root not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as input_stream, target.open("wb") as output_stream:
                shutil.copyfileobj(input_stream, output_stream)
            extracted.append(target)
    return extracted


def _extract_rar_with_libarchive(source: Path, destination: Path) -> list[Path] | None:
    """Use libarchive directly when it is already present on the computer.

    This is the fastest dependency-free path on systems that ship libarchive.
    Windows falls back to its built-in ``tar.exe`` or an installed 7-Zip/WinRAR
    command when no archive DLL is discoverable.
    """

    library_name = ctypes.util.find_library("archive")
    if not library_name:
        return None
    try:
        lib = ctypes.CDLL(library_name)
    except OSError:
        return None

    c_void_p = ctypes.c_void_p
    lib.archive_read_new.restype = c_void_p
    lib.archive_read_support_filter_all.argtypes = [c_void_p]
    lib.archive_read_support_format_all.argtypes = [c_void_p]
    lib.archive_read_open_filename.argtypes = [c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.archive_read_next_header.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    lib.archive_entry_pathname.argtypes = [c_void_p]
    lib.archive_entry_pathname.restype = ctypes.c_char_p
    lib.archive_entry_filetype.argtypes = [c_void_p]
    lib.archive_entry_filetype.restype = ctypes.c_int
    lib.archive_read_data_block.argtypes = [
        c_void_p,
        ctypes.POINTER(c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_longlong),
    ]
    lib.archive_error_string.argtypes = [c_void_p]
    lib.archive_error_string.restype = ctypes.c_char_p
    lib.archive_read_free.argtypes = [c_void_p]

    def error_text(handle: int) -> str:
        raw = lib.archive_error_string(handle)
        return raw.decode("utf-8", "replace") if raw else "Unknown libarchive error"

    handle = lib.archive_read_new()
    if not handle:
        return None
    extracted: list[Path] = []
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    try:
        if lib.archive_read_support_filter_all(handle) < 0 or lib.archive_read_support_format_all(handle) < 0:
            return None
        if lib.archive_read_open_filename(handle, os.fsencode(source), 10240) < 0:
            return None
        while True:
            entry = c_void_p()
            status = lib.archive_read_next_header(handle, ctypes.byref(entry))
            if status == 1:  # ARCHIVE_EOF
                break
            if status < 0:
                raise RuntimeError(error_text(handle))
            raw_name = lib.archive_entry_pathname(entry)
            relative = _safe_relative_name(raw_name.decode("utf-8", "replace") if raw_name else "")
            file_type = lib.archive_entry_filetype(entry)
            is_directory = (file_type & 0o170000) == 0o040000
            if relative is None:
                # Drain an unsafe file entry without writing it.
                while not is_directory:
                    block = c_void_p()
                    size = ctypes.c_size_t()
                    offset = ctypes.c_longlong()
                    result = lib.archive_read_data_block(handle, ctypes.byref(block), ctypes.byref(size), ctypes.byref(offset))
                    if result == 1:
                        break
                    if result < 0:
                        raise RuntimeError(error_text(handle))
                continue
            target = (destination / relative).resolve()
            if target == root or root not in target.parents:
                continue
            if is_directory:
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as output:
                while True:
                    block = c_void_p()
                    size = ctypes.c_size_t()
                    offset = ctypes.c_longlong()
                    result = lib.archive_read_data_block(handle, ctypes.byref(block), ctypes.byref(size), ctypes.byref(offset))
                    if result == 1:
                        break
                    if result < 0:
                        raise RuntimeError(error_text(handle))
                    if size.value:
                        output.seek(offset.value)
                        output.write(ctypes.string_at(block, size.value))
            extracted.append(target)
    finally:
        lib.archive_read_free(handle)
    return extracted


def _archive_command_candidates() -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    override = os.environ.get("B93_ARCHIVE_EXTRACTOR", "").strip()
    if override:
        executable_name = Path(override).name.casefold()
        if "7z" in executable_name:
            override_kind = "7z"
        elif "unrar" in executable_name or "winrar" in executable_name:
            override_kind = "unrar"
        else:
            override_kind = "tar"
        candidates.append((override, override_kind))
    for executable in ("tar.exe", "bsdtar", "tar"):
        resolved = shutil.which(executable)
        if resolved:
            candidates.append((resolved, "tar"))
    for executable in ("7z.exe", "7z", "7zz", "7za", "7zr"):
        resolved = shutil.which(executable)
        if resolved:
            candidates.append((resolved, "7z"))
    if os.name == "nt":
        for root in (os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", "")):
            if root:
                path = Path(root) / "7-Zip" / "7z.exe"
                if path.exists():
                    candidates.append((str(path), "7z"))
        for executable in ("unrar.exe", "WinRAR.exe"):
            resolved = shutil.which(executable)
            if resolved:
                candidates.append((resolved, "unrar"))
    seen: set[str] = set()
    unique: list[tuple[str, str]] = []
    for executable, kind in candidates:
        key = str(Path(executable).expanduser()).casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append((executable, kind))
    return unique



def available_archive_extractors() -> list[str]:
    names: list[str] = []
    library_name = ctypes.util.find_library("archive")
    if library_name:
        names.append(f"libarchive ({library_name})")
    names.extend(Path(executable).name for executable, _kind in _archive_command_candidates())
    return list(dict.fromkeys(names))

def _list_external_archive(executable: str, kind: str, source: Path) -> tuple[bool, list[str], str]:
    try:
        if kind in {"tar", "auto"}:
            result = subprocess.run(
                [executable, "-tf", str(source)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                **hidden_subprocess_kwargs(),
            )
            if result.returncode == 0:
                return True, [line.strip() for line in result.stdout.splitlines() if line.strip()], result.stderr
            if kind == "tar":
                return False, [], result.stderr or result.stdout
        if kind in {"7z", "auto"}:
            result = subprocess.run(
                [executable, "l", "-slt", "-ba", str(source)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                **hidden_subprocess_kwargs(),
            )
            if result.returncode == 0:
                names = [line.split("=", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("Path = ")]
                return True, names, result.stderr
            if kind == "7z":
                return False, [], result.stderr or result.stdout
        if kind in {"unrar", "auto"}:
            result = subprocess.run(
                [executable, "lb", "-p-", str(source)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                **hidden_subprocess_kwargs(),
            )
            if result.returncode in {0, 1} and result.stdout.strip():
                return True, [line.strip() for line in result.stdout.splitlines() if line.strip()], result.stderr
            return False, [], result.stderr or result.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return False, [], str(exc)
    return False, [], "Unsupported archive extractor"


def _extract_external_archive(executable: str, kind: str, source: Path, destination: Path) -> tuple[bool, str]:
    try:
        if kind in {"tar", "auto"}:
            command = [executable, "-xf", str(source), "-C", str(destination)]
        elif kind == "7z":
            command = [executable, "x", "-y", f"-o{destination}", str(source)]
        else:
            command = [executable, "x", "-y", "-p-", str(source), str(destination) + os.sep]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            **hidden_subprocess_kwargs(),
        )
        return result.returncode in {0, 1} and any(destination.rglob("*")), result.stderr or result.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def safe_extract_rar(source: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    direct = _extract_rar_with_libarchive(source, destination)
    if direct is not None:
        return direct

    errors: list[str] = []
    for executable, kind in _archive_command_candidates():
        listed, names, detail = _list_external_archive(executable, kind, source)
        if not listed:
            errors.append(f"{Path(executable).name}: {detail.strip()[:220]}")
            continue
        unsafe = [name for name in names if _safe_relative_name(name) is None]
        if unsafe:
            raise ValueError(f"The RAR/CBR contains an unsafe path and was not extracted: {unsafe[0]}")
        shutil.rmtree(destination, ignore_errors=True)
        destination.mkdir(parents=True, exist_ok=True)
        extracted, detail = _extract_external_archive(executable, kind, source, destination)
        if not extracted:
            errors.append(f"{Path(executable).name}: {detail.strip()[:220]}")
            continue
        root = destination.resolve()
        safe_files: list[Path] = []
        for path in destination.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            resolved = path.resolve()
            if root in resolved.parents:
                safe_files.append(resolved)
        return safe_files
    detail = "\n".join(error for error in errors if error)
    raise RuntimeError(
        "This RAR/CBR could not be opened. Windows 11's archive support or 7-Zip is required. "
        "Install 7-Zip and try again."
        + (f"\n\nExtractor details:\n{detail}" if detail else "")
    )


def pdf_to_images(source: Path, destination: Path, dpi: int = 180) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    document = fitz.open(source)
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    output: list[Path] = []
    try:
        for index, page in enumerate(document, 1):
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            path = destination / f"page-{index:04d}.png"
            pixmap.save(path)
            output.append(path)
    finally:
        document.close()
    return output


def _copy_or_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_image(source: Path, destination_stem: Path) -> Path:
    """Prepare one image quickly while retaining its original lossless/compact form.

    Earlier builds recompressed every JPEG page to a default-compression RGBA PNG
    during import. A 190-page volume could therefore take many minutes before the
    project even opened. Ordinary correctly oriented images are now copied or
    hard-linked and converted to a true PNG only immediately before translation.
    """

    suffix = source.suffix.lower() if source.suffix.lower() in IMAGE_EXTENSIONS else ".png"
    # ``verify`` must run before operations such as ``getexif`` on some Pillow
    # decoders (notably PNG). Validate first, then reopen only to inspect the
    # orientation tag. This keeps import fast without decoding the full page.
    with Image.open(source) as image:
        image.verify()
    with Image.open(source) as image:
        orientation = int(image.getexif().get(274, 1) or 1)
    if orientation == 1:
        destination = destination_stem.with_suffix(suffix)
        _copy_or_link(source, destination)
        return destination

    destination = destination_stem.with_suffix(".png")
    with Image.open(source) as image:
        corrected = ImageOps.exif_transpose(image)
        mode = "RGBA" if "A" in corrected.getbands() else "RGB"
        corrected.convert(mode).save(destination, "PNG", compress_level=1)
    return destination


def image_to_backend_png(source: Path, destination: Path) -> Path:
    """Write a genuine, orientation-correct PNG for the backend's current page."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        mode = "RGBA" if "A" in image.getbands() else "RGB"
        image.convert(mode).save(destination, "PNG", compress_level=1)
    return destination


def prepare_sources(
    source_path: Path,
    project_folder: Path,
    dpi: int = 180,
    on_progress: ProgressCallback | None = None,
) -> list[tuple[Path, str]]:
    """Copy a manga source into deterministic prepared pages.

    The source may be a folder or one image/PDF/ZIP/CBZ/RAR/CBR file. Returns
    ``(prepared_path, original_relative_name)`` pairs in reading order.
    """

    source_path = source_path.expanduser().resolve()
    source_copy = project_folder / "source"
    prepared = project_folder / "prepared"
    working = project_folder / "working"
    for directory in (source_copy, prepared, working):
        directory.mkdir(parents=True, exist_ok=True)

    supported = iter_supported_files(source_path)
    if not supported:
        return []

    source_root = source_path if source_path.is_dir() else source_path.parent
    prepared_pages: list[tuple[Path, str]] = []
    page_number = 1
    for source_index, source in enumerate(supported, 1):
        relative = source.relative_to(source_root) if source_path.is_dir() else Path(source.name)
        copied = source_copy / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, copied)
        suffix = source.suffix.lower()
        candidates: list[Path] = []
        if suffix in IMAGE_EXTENSIONS:
            candidates = [copied]
        elif suffix == ".pdf":
            candidates = pdf_to_images(copied, working / f"pdf-{source_index:05d}", dpi=dpi)
        elif suffix in ZIP_EXTENSIONS:
            extracted = safe_extract_zip(copied, working / f"archive-{source_index:05d}")
            candidates = sorted(
                [path for path in extracted if path.suffix.lower() in IMAGE_EXTENSIONS],
                key=lambda path: natural_key(path.as_posix()),
            )
        elif suffix in RAR_EXTENSIONS:
            extracted = safe_extract_rar(copied, working / f"archive-{source_index:05d}")
            candidates = sorted(
                [path for path in extracted if path.suffix.lower() in IMAGE_EXTENSIONS],
                key=lambda path: natural_key(path.as_posix()),
            )

        for candidate_index, candidate in enumerate(candidates, 1):
            destination = prepare_image(candidate, prepared / f"page-{page_number:05d}")
            original_label = relative.as_posix()
            if len(candidates) > 1:
                try:
                    nested = candidate.relative_to(working / f"archive-{source_index:05d}").as_posix()
                except ValueError:
                    nested = candidate.name
                original_label += f" :: {nested}"
            prepared_pages.append((destination, original_label))
            if on_progress:
                on_progress(page_number, 0, f"Prepared page {page_number}: {candidate.name}")
            page_number += 1
    if on_progress:
        on_progress(len(prepared_pages), len(prepared_pages), f"Prepared {len(prepared_pages)} page(s).")
    return prepared_pages


def make_thumbnail(source: Path, destination: Path, size: tuple[int, int] = (260, 380)) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        # JPEG draft decoding avoids expanding a 2.6-megapixel page merely to
        # produce an 84x122 UI thumbnail.
        try:
            image.draft("RGB", size)
        except Exception:
            pass
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, "#161b22")
        canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
        canvas.save(destination, "JPEG", quality=86)
    return destination


def images_to_pdf(images: Iterable[Path], output: Path) -> Path:
    paths = list(images)
    if not paths:
        raise ValueError("No pages are available to export.")
    converted: list[Image.Image] = []
    try:
        for path in paths:
            with Image.open(path) as source:
                source = ImageOps.exif_transpose(source)
                canvas = Image.new("RGB", source.size, "white")
                if source.mode == "RGBA":
                    canvas.paste(source, mask=source.getchannel("A"))
                else:
                    canvas.paste(source.convert("RGB"))
                converted.append(canvas)
        output.parent.mkdir(parents=True, exist_ok=True)
        converted[0].save(output, save_all=True, append_images=converted[1:], resolution=150)
    finally:
        for image in converted:
            image.close()
    return output


def images_to_zip(images: Iterable[Path], output: Path) -> Path:
    paths = list(images)
    if not paths:
        raise ValueError("No pages are available to export.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, path in enumerate(paths, 1):
            name = f"page-{index:05d}.png"
            if path.suffix.lower() == ".png":
                archive.write(path, name)
                continue
            with Image.open(path) as source:
                source = ImageOps.exif_transpose(source)
                mode = "RGBA" if "A" in source.getbands() else "RGB"
                buffer = io.BytesIO()
                source.convert(mode).save(buffer, "PNG", compress_level=1)
                archive.writestr(name, buffer.getvalue())
    return output
