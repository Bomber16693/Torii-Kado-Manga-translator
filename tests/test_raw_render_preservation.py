from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from b93torii.translator import promote_raw_outputs


def main() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        raw_dir = root / "raw"
        final_dir = root / "final"
        raw_dir.mkdir()
        raw = raw_dir / "rendered.png"
        image = Image.new("RGB", (53, 71), "white")
        image.putpixel((17, 29), (3, 7, 11))
        image.save(raw, compress_level=9)
        before = raw.read_bytes()
        outputs = promote_raw_outputs(raw_dir, final_dir, expected_count=1)
        assert len(outputs) == 1
        assert outputs[0].read_bytes() == before, "raw PNG must be copied byte-for-byte without normalisation"
        with Image.open(outputs[0]) as saved:
            assert saved.size == (53, 71), "raw output dimensions must not be resized"
    print("raw backend output preservation: PASS")


if __name__ == "__main__":
    main()
