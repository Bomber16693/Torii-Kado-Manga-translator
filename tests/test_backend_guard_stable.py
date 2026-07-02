from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b93torii.backend_guard import ensure_backend_compatibility

with tempfile.TemporaryDirectory() as temp:
    backend = Path(temp)
    detection = backend / "manga_translator" / "detection"
    mask = backend / "manga_translator" / "mask_refinement"
    detection.mkdir(parents=True)
    mask.mkdir(parents=True)
    (detection / "__init__.py").write_text(
        "from .default import DefaultDetector\nfrom .paddle_rust import PaddleDetector\n",
        encoding="utf-8",
    )
    (mask / "text_mask_utils.py").write_text(
        "import numpy as np\nimport cv2\n"
        "from pydensecrf.utils import compute_unary, unary_from_softmax\n"
        "import pydensecrf.densecrf as dcrf\n"
        "def refine_mask(rgbimg, rawmask):\n    return rawmask\n",
        encoding="utf-8",
    )
    changes = ensure_backend_compatibility(backend)
    assert "optional Rust detector guard" in changes
    assert "optional DenseCRF fallback" in changes
    detection_text = (detection / "__init__.py").read_text(encoding="utf-8")
    mask_text = (mask / "text_mask_utils.py").read_text(encoding="utf-8")
    assert "B93_OPTIONAL_RUST_DETECTOR_STABLE_V2010" in detection_text
    assert "B93_OPTIONAL_DENSECRF_STABLE_V2010" in mask_text
    assert ensure_backend_compatibility(backend) == []
