"""Number recognition for a verified upgrade panel. Never initiates a purchase."""
from copy import copy
from typing import Any

import numpy as np
from PIL import Image


def exact_number(reader: Any, crop: Image.Image, expected: int, *, upright: bool = False) -> bool:
    """Require a single high-confidence value, with orientation chosen before OCR."""
    try:
        if upright:
            # On a narrow 71 → -49 panel the classifier rotates 49 into 6h.
            # RapidOCR retains use_cls on the instance, so isolate the override.
            result = copy(reader.engine)(np.asarray(crop.convert("RGB")), use_cls=False)
        else:
            result = reader.run(crop)
        return (
            tuple(result.txts or ()) == (str(expected),)
            and len(result.scores or ()) == 1
            and .98 <= float(result.scores[0]) <= 1
        )
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
        return False
