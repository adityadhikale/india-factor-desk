"""Invented AMFI NAVAll.txt, portal history, and mfapi JSON excerpts for offline tests."""

from __future__ import annotations

import json

import pandas as pd

NAV_ALL_EXCERPT = "\n".join(
    [
        "Scheme Code;ISIN Div Payout/ ISIN Growth;ISIN Div Reinvestment;"
        "Scheme Name;Plan;Option;Net Asset Value;Date",
        "",
        "Open Ended Schemes ( Equity Scheme - Mid Cap Fund )",
        "",
        "Axis Mutual Fund",
        "",
        "120505;INF846K01EH3;-;Axis Midcap Fund;Direct Plan;Growth Option;139.34;01-Dec-2026",
        "120506;INF846K01EI1;INF846K01EJ9;Axis Midcap Fund;"
        "Direct Plan;IDCW Option;45.12;01-Dec-2026",
        "120503;INF846K01EF7;-;Axis Midcap Fund;Regular Plan;Growth Option;121.80;01-Dec-2026",
        "120504;INF846K01EG5;-;Axis Midcap Fund;Regular Plan;IDCW Option;39.10;01-Dec-2026",
        "135762;INF846K01WO1;-;Axis Children's Fund;Direct Plan;Growth Option;31.76;01-Dec-2026",
        "",
    ]
)

PORTAL_HISTORY_EXCERPT = "\n".join(
    [
        "Scheme Code;NAV Name;Plan;Option;ISIN Div Payout/ISIN Growth;"
        "ISIN Div Reinvestment;Net Asset Value;Date",
        "",
        "Open Ended Schemes ( Equity Scheme - Mid Cap Fund )",
        "",
        "Axis Mutual Fund",
        "120505;Axis Midcap Fund - Direct Plan - Growth;Direct Plan;"
        "Growth Option;INF846K01EH3;;137.90;02-Nov-2026",
        "120505;Axis Midcap Fund - Direct Plan - Growth;Direct Plan;"
        "Growth Option;INF846K01EH3;;139.34;03-Nov-2026",
        "",
    ]
)


def make_mfapi_json(
    dates: pd.DatetimeIndex,
    navs: list[float],
    *,
    scheme_code: str = "120505",
    scheme_name: str = "Axis Midcap Fund - Direct Plan - Growth",
) -> bytes:
    """Build an mfapi-shaped JSON payload (newest-first ``dd-mm-yyyy``)."""
    rows = [
        {"date": d.strftime("%d-%m-%Y"), "nav": f"{v:.4f}"}
        for d, v in reversed(list(zip(dates, navs, strict=True)))
    ]
    payload = {
        "meta": {
            "fund_house": "Axis Mutual Fund",
            "scheme_type": "Open Ended Schemes",
            "scheme_category": "Equity Scheme - Mid Cap Fund",
            "scheme_code": int(scheme_code),
            "scheme_name": scheme_name,
        },
        "data": rows,
        "status": "SUCCESS",
    }
    return json.dumps(payload).encode("utf-8")
