"""The factor models a regression can use (E1): CAPM, FF3, Carhart, FF5 and FF6.

Each model is a tuple of factor codes in canonical order. FF6 is FF5 plus the momentum factor
``mom`` (Fama & French 2018). Carhart is FF3 plus momentum (Carhart 1997), the model of the India
factor set, which publishes no profitability or investment factor. Which models a sample supports
follows from its factor layout (``factor_sets``): ``available_models``.
``mom`` is a long-short spread, so, like the other spreads, it enters the regression as published;
only the subject's return has RF subtracted.

Pure constants; no I/O.
"""

from __future__ import annotations

from typing import Literal

from factordesk.analytics.sample import FACTOR_CODES, AnalysisSample
from factordesk.factor_sets import layout_of_codes

ModelName = Literal["capm", "ff3", "carhart", "ff5", "ff6"]

MODELS: dict[ModelName, tuple[str, ...]] = {
    "capm": ("mkt_rf",),
    "ff3": ("mkt_rf", "smb", "hml"),
    "carhart": ("mkt_rf", "smb", "hml", "mom"),
    "ff5": FACTOR_CODES,
    "ff6": (*FACTOR_CODES, "mom"),
}
"""Model name -> factor codes, canonical order."""

MODEL_ORDER: tuple[ModelName, ...] = ("capm", "ff3", "ff5", "ff6")
"""Alpha-strip models of the Ken French sets, by number of factors (an order, not a ranking)."""

ALL_MODEL_ORDER: tuple[ModelName, ...] = ("capm", "ff3", "carhart", "ff5", "ff6")
"""Every model, by number of factors."""

MODEL_LABELS: dict[ModelName, str] = {
    "capm": "CAPM",
    "ff3": "FF3",
    "carhart": "Carhart",
    "ff5": "FF5",
    "ff6": "FF6",
}


def model_codes(model: str) -> tuple[str, ...]:
    """The factor codes of ``model``; ``ValueError`` for an unknown name."""
    if model not in MODELS:
        raise ValueError(f"unknown factor model {model!r}; known: {', '.join(ALL_MODEL_ORDER)}")
    return MODELS[model]


def strip_models(sample: AnalysisSample) -> tuple[ModelName, ...]:
    """The alpha-strip models of the sample's factor layout (FF5 layout: CAPM, FF3, FF5, FF6;
    FF3 layout: CAPM, FF3, Carhart). ``ValueError`` for a sample of no known layout."""
    names = layout_of_codes(sample.base_codes).strip_models
    return tuple(m for m in ALL_MODEL_ORDER if m in names)


def available_models(sample: AnalysisSample) -> tuple[ModelName, ...]:
    """Every model whose factors the sample carries, by number of factors."""
    have = set(sample.factor_codes)
    return tuple(m for m in ALL_MODEL_ORDER if set(MODELS[m]) <= have)
