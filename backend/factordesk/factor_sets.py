"""Factor-set registry: which factors each regional factor library publishes, and how they are used.

A *layout* is the shape of a factor frame: its base factor columns (always present, in order), the
optional momentum column, and the regression models that frame supports. Two layouts exist:

- ``FF5``: the Ken French five factors (``Mkt-RF, SMB, HML, RMW, CMA``) plus momentum ``Mom``.
  Used by the US and Developed Europe sets. Report models FF5 and FF6; alpha strip CAPM, FF3,
  FF5, FF6.
- ``FF3``: the market, size and value factors (``Mkt-RF, SMB, HML``) plus momentum. Used by the
  India set (IIM Ahmedabad four-factor library: Agarwalla, Jacob and Varma, 2013). Report models
  FF3 and Carhart (FF3 plus momentum, Carhart 1997); alpha strip CAPM, FF3, Carhart.

A *factor set* is one published library: its layout, the currency its returns are in, and where it
comes from. Every factor frame carries ``attrs["currency"]``; conversion starts from it
(CODING_STANDARDS section 1).

Every frame names its columns the same way whatever the source calls them: the market excess
return is ``Mkt-RF`` and momentum is ``Mom`` (the Europe and IIMA files say ``WML``, the IIMA
market column is ``MF``); the loaders rename on parse.

Pure constants; no I/O. Nothing here imports from the rest of the package, so every layer can use
it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

LayoutName = Literal["ff5", "ff3"]
FactorSetKey = Literal["us", "europe", "india", "india_nowcast"]
"""Every registered factor set. The API exposes a subset until a set's loader is wired."""
CurrencyCode = Literal["USD", "EUR", "INR"]
Region = Literal["us", "europe", "india"]
"""The market a factor set describes. Region-specific inputs (the Nifty 50 world-beta block, the
India macro panel) follow the region, not the set key, so every India set gets them."""

FACTOR_COLUMN_CODES: dict[str, str] = {
    "Mkt-RF": "mkt_rf",
    "SMB": "smb",
    "HML": "hml",
    "RMW": "rmw",
    "CMA": "cma",
}
"""Factor frame column -> code name, for every base factor of every layout, canonical order."""
RF_COLUMN = "RF"
MOMENTUM_COLUMN = "Mom"
MOMENTUM_CODE = "mom"


@dataclass(frozen=True)
class FactorLayout:
    """The columns of a factor frame and the models it supports."""

    name: LayoutName
    base_columns: tuple[str, ...]
    """Factor columns every row needs (``RF`` is required as well, and listed separately)."""
    base_model: str
    """The report model on the base factors only (FF5, FF3)."""
    momentum_model: str
    """The report model on the base factors plus momentum (FF6, Carhart)."""
    strip_models: tuple[str, ...]
    """Models of the alpha strip, by number of factors (an order, not a ranking)."""

    @property
    def base_codes(self) -> tuple[str, ...]:
        return tuple(FACTOR_COLUMN_CODES[c] for c in self.base_columns)

    @property
    def report_models(self) -> tuple[str, str]:
        return (self.base_model, self.momentum_model)


FF5_LAYOUT = FactorLayout(
    name="ff5",
    base_columns=("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
    base_model="ff5",
    momentum_model="ff6",
    strip_models=("capm", "ff3", "ff5", "ff6"),
)
FF3_LAYOUT = FactorLayout(
    name="ff3",
    base_columns=("Mkt-RF", "SMB", "HML"),
    base_model="ff3",
    momentum_model="carhart",
    strip_models=("capm", "ff3", "carhart"),
)
LAYOUTS: tuple[FactorLayout, ...] = (FF5_LAYOUT, FF3_LAYOUT)
"""Every layout, the widest first: a frame is matched against them in this order."""


@dataclass(frozen=True)
class FactorSetSpec:
    """One regional factor library."""

    key: FactorSetKey
    label: str
    """Short display label ("US", "Europe", "India")."""
    long_label: str
    layout: FactorLayout
    currency: CurrencyCode
    """Currency the published returns (and RF) are in."""
    source_label: str
    source_url: str
    citation: str | None
    us_sections: bool
    """True when the world-beta, macro and energy sections run (on US inputs) for this set."""
    shrinkage: bool
    """True when the shrunk-beta section runs (its prior is built from US portfolios)."""
    region: Region
    """The market the set describes (see ``Region``)."""
    nowcast: bool = False
    """True when the rows after the published library's last date are a CREST nowcast
    (``data.india_nowcast``): the momentum column is empty there, so the momentum model and the
    alpha strip stop at the library's last date while the base models run to the nowcast's."""

    @property
    def default_model(self) -> str:
        """The report model of a request that names none: the momentum model for the published
        India library (Carhart), the base model elsewhere (FF5; FF3 for the India nowcast, whose
        momentum column ends at the library's last date)."""
        if self.region == "india" and not self.nowcast:
            return self.layout.momentum_model
        return self.layout.base_model


IIMA_SOURCE_URL = "https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/"
IIMA_CITATION = (
    "Agarwalla, S. K., Jacob, J. and Varma, J. R. (2013), Four factor model in Indian equities "
    "market, Working Paper W.P. No. 2013-09-05, Indian Institute of Management, Ahmedabad."
)

FACTOR_SET_SPECS: dict[FactorSetKey, FactorSetSpec] = {
    "us": FactorSetSpec(
        key="us",
        label="US",
        long_label="US",
        layout=FF5_LAYOUT,
        currency="USD",
        source_label="Kenneth R. French Data Library",
        source_url="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
        citation=None,
        us_sections=True,
        shrinkage=True,
        region="us",
    ),
    "europe": FactorSetSpec(
        key="europe",
        label="Europe",
        long_label="Developed Europe",
        layout=FF5_LAYOUT,
        currency="USD",
        source_label="Kenneth R. French Data Library",
        source_url="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
        citation=None,
        us_sections=True,
        shrinkage=False,
        region="europe",
    ),
    "india": FactorSetSpec(
        key="india",
        label="India",
        long_label="India",
        layout=FF3_LAYOUT,
        currency="INR",
        source_label="IIM Ahmedabad Indian Fama-French-Momentum data library",
        source_url=IIMA_SOURCE_URL,
        citation=IIMA_CITATION,
        us_sections=False,
        shrinkage=False,
        region="india",
    ),
    "india_nowcast": FactorSetSpec(
        key="india_nowcast",
        label="India nowcast",
        long_label="India (IIMA + CREST nowcast)",
        layout=FF3_LAYOUT,
        currency="INR",
        source_label="IIM Ahmedabad data library, extended by the CREST proxy nowcast",
        source_url=IIMA_SOURCE_URL,
        citation=IIMA_CITATION,
        us_sections=False,
        shrinkage=False,
        region="india",
        nowcast=True,
    ),
}


def factor_set_spec(key: str) -> FactorSetSpec:
    """The spec of ``key``; ``ValueError`` for an unknown set."""
    if key not in FACTOR_SET_SPECS:
        raise ValueError(f"unknown factor set {key!r}; use one of {list(FACTOR_SET_SPECS)}")
    return FACTOR_SET_SPECS[key]


def layout_of_columns(columns: Iterable[object]) -> FactorLayout:
    """The layout a factor frame's columns match; ``ValueError`` when they match none.

    A frame matches a layout when it has every base column of it and ``RF``, and no base column
    of a wider layout (a frame with ``RMW`` but no ``CMA`` is malformed, not an FF3 frame).
    """
    present = {str(c) for c in columns}
    if RF_COLUMN not in present:
        raise ValueError(f"factor frame is missing columns {[RF_COLUMN]}")
    all_base = set(FACTOR_COLUMN_CODES)
    for layout in LAYOUTS:
        if set(layout.base_columns) <= present and not (present & all_base) - set(
            layout.base_columns
        ):
            return layout
    widest = LAYOUTS[0].base_columns
    missing = [c for c in widest if c not in present]
    raise ValueError(f"factor frame is missing columns {missing}")


def layout_of_codes(codes: tuple[str, ...]) -> FactorLayout:
    """The layout whose base codes are exactly ``codes``; ``ValueError`` otherwise."""
    for layout in LAYOUTS:
        if layout.base_codes == tuple(codes):
            return layout
    raise ValueError(f"no factor layout has the base factors {list(codes)}")
