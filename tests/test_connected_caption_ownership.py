from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageDraw

from b93torii.box_geometry import (
    box_shape,
    normalise_automatic_ownership,
    overlap_ratio_smaller,
    owned_page_mask,
)
from b93torii.imaging import render_text_boxes_with_metrics, restore_mask_from_clean
from b93torii.models import TextBox


def png_bytes(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def main() -> None:
    width, height = 500, 320
    clean_image = Image.new("RGB", (width, height), (210, 120, 125))
    draw = ImageDraw.Draw(clean_image)
    draw.rectangle((70, 60, 245, 255), fill=(248, 190, 190))
    draw.rectangle((240, 105, 390, 215), fill=(248, 190, 190))
    clean = png_bytes(clean_image)

    left = TextBox(
        x=70,
        y=60,
        width=176,
        height=196,
        text="THE LARGE LEFT CAPTION MUST STAY",
        font_size=24,
        stroke_width=0,
        auto_fit=True,
        detected_box=(92, 95, 215, 228),
        boundary_points=[[70, 60], [245, 60], [245, 255], [70, 255]],
        boundary_mode="auto",
    )
    small = TextBox(
        x=70,
        y=60,
        width=321,
        height=196,
        text="A sightseeing trail",
        font_size=22,
        stroke_width=0,
        auto_fit=True,
        detected_box=(275, 128, 365, 190),
        boundary_points=[
            [70, 60],
            [245, 60],
            [245, 105],
            [390, 105],
            [390, 215],
            [245, 215],
            [245, 255],
            [70, 255],
        ],
        boundary_mode="auto",
    )
    boxes = [left, small]

    owned = owned_page_mask(small, boxes, (width, height), gap=2)
    assert np.count_nonzero(owned[95:228, 92:215]) == 0
    assert np.count_nonzero(owned[128:190, 275:365]) > 500

    left_only, _ = render_text_boxes_with_metrics(clean, [left])
    both, metrics = render_text_boxes_with_metrics(clean, boxes)
    assert len(metrics) == 2 and all(metric.overflow == 0 for metric in metrics)
    left_pixels = cv2.imdecode(np.frombuffer(left_only, np.uint8), cv2.IMREAD_COLOR)
    both_pixels = cv2.imdecode(np.frombuffer(both, np.uint8), cv2.IMREAD_COLOR)
    changed = np.max(
        np.abs(left_pixels[95:228, 92:215].astype(np.int16) - both_pixels[95:228, 92:215].astype(np.int16)),
        axis=2,
    ) > 10
    assert int(np.count_nonzero(changed)) == 0

    before = np.asarray(Image.open(io.BytesIO(both)).convert("RGB")).copy()
    restored = restore_mask_from_clean(both, clean, owned, feather=1, inside_only=True)
    after = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(restored, np.uint8), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    neighbour_delta = np.max(
        np.abs(before[95:228, 92:215].astype(np.int16) - after[95:228, 92:215].astype(np.int16)),
        axis=2,
    )
    assert int(np.count_nonzero(neighbour_delta > 8)) == 0

    before_overlap = overlap_ratio_smaller(box_shape(left), box_shape(small))
    changed_count = normalise_automatic_ownership(boxes, (width, height), gap=2)
    after_overlap = overlap_ratio_smaller(box_shape(left), box_shape(small))
    assert before_overlap > 0.9
    assert changed_count == 1
    assert after_overlap == 0.0
    assert small.x >= 240

    print("connected caption ownership, isolated cleanup/rendering and physical boundary split: PASS")


if __name__ == "__main__":
    main()
