from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

_DETECTION_MARKER = "B93_OPTIONAL_RUST_DETECTOR_STABLE_V2010"
_DENSECRF_MARKER = "B93_OPTIONAL_DENSECRF_STABLE_V2010"


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".b93tmp")
    temporary.write_text(text, encoding="utf-8", newline="")
    os.replace(temporary, path)


def _backup_once(path: Path) -> None:
    backup = path.with_suffix(path.suffix + ".before-b93-stable.bak")
    if not backup.exists():
        shutil.copy2(path, backup)


def _clear_pycache(path: Path) -> None:
    cache = path.parent / "__pycache__"
    if not cache.exists():
        return
    stem = path.stem.casefold()
    for item in cache.iterdir():
        if item.is_file() and item.name.casefold().startswith(stem + "."):
            try:
                item.unlink()
            except OSError:
                pass


def _patch_optional_rust_detector(path: Path) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if _DETECTION_MARKER in text:
        return False
    pattern = re.compile(r"(?m)^from \.paddle_rust import PaddleDetector\s*$")
    replacement = f'''# {_DETECTION_MARKER}
try:
    from .paddle_rust import PaddleDetector
    _B93_HAS_RUST_PADDLE = True
    _B93_RUST_PADDLE_ERROR = None
except (ImportError, OSError) as _b93_rust_import_error:
    _B93_HAS_RUST_PADDLE = False
    _B93_RUST_PADDLE_ERROR = _b93_rust_import_error

    class PaddleDetector:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "The optional Paddle/Rust detector is unavailable. "
                "Use the default detector or repair the Rust backend component."
            ) from _B93_RUST_PADDLE_ERROR'''
    patched, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        return False
    _backup_once(path)
    _atomic_write(path, patched)
    _clear_pycache(path)
    return True


def _patch_optional_densecrf(path: Path) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if _DENSECRF_MARKER in text:
        return False
    import_pattern = re.compile(
        r"(?m)^from pydensecrf\.utils import compute_unary, unary_from_softmax\s*\n"
        r"^import pydensecrf\.densecrf as dcrf\s*$"
    )
    import_replacement = f'''# {_DENSECRF_MARKER}
try:
    from pydensecrf.utils import unary_from_softmax
    import pydensecrf.densecrf as dcrf
    _B93_HAS_DENSECRF = True
except (ImportError, OSError):
    unary_from_softmax = None
    dcrf = None
    _B93_HAS_DENSECRF = False'''
    patched, count = import_pattern.subn(import_replacement, text, count=1)
    if count != 1:
        return False
    function_pattern = re.compile(r"(?m)^def refine_mask\(rgbimg, rawmask\):\s*$")
    function_replacement = '''def refine_mask(rgbimg, rawmask):
    if not _B93_HAS_DENSECRF:
        fallback = rawmask[:, :, 0] if len(rawmask.shape) == 3 else rawmask
        fallback = np.ascontiguousarray(fallback, dtype=np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(fallback, cv2.MORPH_CLOSE, kernel)'''
    patched, count = function_pattern.subn(function_replacement, patched, count=1)
    if count != 1:
        return False
    _backup_once(path)
    _atomic_write(path, patched)
    _clear_pycache(path)
    return True


def ensure_backend_compatibility(backend: str | Path) -> list[str]:
    root = Path(backend)
    changes: list[str] = []
    detection = root / "manga_translator" / "detection" / "__init__.py"
    mask = root / "manga_translator" / "mask_refinement" / "text_mask_utils.py"
    if _patch_optional_rust_detector(detection):
        changes.append("optional Rust detector guard")
    if _patch_optional_densecrf(mask):
        changes.append("optional DenseCRF fallback")
    return changes
