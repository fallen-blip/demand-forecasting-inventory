"""Syntetos-Boylan demand classification (ADI and CV squared).

* ADI, the average inter-demand interval, is the number of weeks divided by the
  number of weeks with demand. ADI = 1 means demand every week.
* CV squared is the squared coefficient of variation (population standard
  deviation over mean) of the non-zero demand sizes.

With the usual cut-offs (ADI 1.32, CV squared 0.49) the four classes are:

==============  ===========  ===========
class           ADI          CV squared
==============  ===========  ===========
smooth          < 1.32       < 0.49
erratic         < 1.32       >= 0.49
intermittent    >= 1.32      < 0.49
lumpy           >= 1.32      >= 0.49
==============  ===========  ===========
"""

from __future__ import annotations

import numpy as np

CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def adi_cv2(y: np.ndarray) -> tuple[float, float]:
    """ADI and CV squared of one demand series (NaN weeks are ignored)."""
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    nonzero = y[y > 0]
    if nonzero.size == 0:
        return float("inf"), 0.0
    adi = y.size / nonzero.size
    mean = nonzero.mean()
    cv2 = float((nonzero.std(ddof=0) / mean) ** 2) if nonzero.size > 1 else 0.0
    return float(adi), cv2


def classify(adi: float, cv2: float, adi_threshold: float = 1.32, cv2_threshold: float = 0.49) -> str:
    """Map an (ADI, CV squared) pair to one of the four demand classes."""
    if adi < adi_threshold:
        return "smooth" if cv2 < cv2_threshold else "erratic"
    return "intermittent" if cv2 < cv2_threshold else "lumpy"


def classify_series(
    y: np.ndarray, adi_threshold: float = 1.32, cv2_threshold: float = 0.49
) -> tuple[str, float, float]:
    """Class, ADI and CV squared of one series."""
    adi, cv2 = adi_cv2(y)
    return classify(adi, cv2, adi_threshold, cv2_threshold), adi, cv2
