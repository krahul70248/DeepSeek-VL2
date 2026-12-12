"""Decode the model's visual-grounding coordinates as data."""

import json
import re


def parse_grounding_boxes(response):
    """Return (label, box) pairs for valid normalized rectangles."""
    # Parse adjacent, complete ref/det groups. Independent lists can pair an
    # orphan detection with the wrong label or discard a valid earlier group
    # when a streamed response ends in a partial group.
    field = r"((?:(?!<\|/?(?:ref|det)\|>).)*)"
    groups = re.finditer(
        r"<\|ref\|>" + field + r"<\|/ref\|>\s*<\|det\|>" + field + r"<\|/det\|>",
        response, flags=re.DOTALL,
    )
    boxes = []
    for group in groups:
        label, detection = group.groups()
        try:
            coordinates = json.loads(detection)
        except (ValueError, RecursionError):
            continue
        if not isinstance(coordinates, list):
            continue
        for box in coordinates:
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(value) is not int or not 0 <= value <= 999
                       for value in box)
                or box[0] > box[2]
                or box[1] > box[3]
            ):
                continue
            boxes.append((label, box))
    return boxes
