"""Small invented excerpts in the layout of the IIM Ahmedabad four-factor CSVs (offline tests).

The layout matches the real files (header ``Date,SMB,HML,WML,MF,RF``, plain ASCII CSV, percent
values, literal ``NA`` for missing cells, weekend sessions kept, monthly values equal to the
compounded daily returns skipping ``NA``). All numbers are invented; no real IIMA data is kept in
the repository.
"""

from __future__ import annotations

import math

IIMA_INDEX_HTML = """\
<!doctype html>
<html>
<body>
  <a href="DATA/2025-09_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv">
    Sep 2025 Daily
  </a>
  <a href="DATA/2025-12_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv">
    Dec 2025 Daily
  </a>
  <a href="DATA/2025-12_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv">
    Dec 2025 Monthly
  </a>
</body>
</html>
"""

HEADER = "Date,SMB,HML,WML,MF,RF"

# (date_str, SMB, HML, WML, MF, RF) in percent (None -> "NA").
# 2025-11-01 is a Saturday (special/Muhurat session); 2025-10-01 is all-NA;
# 2025-11-10 has NA spreads.
_DailyRow = tuple[str, float | None, float | None, float | None, float | None, float | None]
_DAILY_ROWS: tuple[_DailyRow, ...] = (
    ("2025-10-01", None, None, None, None, None),
    ("2025-10-02", 0.35, -0.20, 0.45, 0.80, 0.020),
    ("2025-10-03", -0.15, 0.30, -0.10, -0.40, 0.018),
    ("2025-10-31", 0.25, 0.10, 0.20, 0.55, 0.054),
    ("2025-11-01", 0.12, -0.08, 0.15, 0.30, 0.018),  # Saturday session
    ("2025-11-10", None, None, None, -0.25, 0.036),
    ("2025-11-28", 0.40, -0.12, 0.05, 0.60, 0.020),
    ("2025-12-01", -0.22, 0.18, -0.30, -0.50, 0.054),
    ("2025-12-15", 0.18, 0.05, 0.25, 0.70, 0.036),
    ("2025-12-31", 0.05, -0.10, 0.12, 0.15, 0.018),
)


def _fmt(val: float | None) -> str:
    return "NA" if val is None else f"{val}"


IIMA_DAILY_EXCERPT = (
    HEADER
    + "\n"
    + "\n".join(
        f"{d},{_fmt(s)},{_fmt(h)},{_fmt(w)},{_fmt(m)},{_fmt(r)}" for d, s, h, w, m, r in _DAILY_ROWS
    )
    + "\n"
)


def _compound_month(month: str) -> str:
    rows = [r for r in _DAILY_ROWS if r[0].startswith(month)]
    cols: list[str] = []
    for col_idx in range(1, 6):
        vals = [float(v) for r in rows if (v := r[col_idx]) is not None]
        if not vals:
            cols.append("NA")
        else:
            comp = math.prod(1.0 + v / 100.0 for v in vals) - 1.0
            cols.append(f"{comp * 100.0:.12f}")
    return f"{month},{','.join(cols)}"


IIMA_MONTHLY_EXCERPT = (
    HEADER + "\n" + "\n".join(_compound_month(m) for m in ("2025-10", "2025-11", "2025-12")) + "\n"
)
