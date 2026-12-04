"""Static HTML panel of the ``global_exposure`` section (WP6, India factor sets).

Registered at position 506 as ``global_exposure``, right after the world beta panel, as on the
dashboard. One table: the world beta (with its same-day and next-day parts on daily data), the
alpha a year without and with the world factor, and R² without and with it. The summary warning,
when there is one, is the reading line; the method sits in the footnote.
"""

from __future__ import annotations

from factordesk.report.panel_registry import register_panel
from factordesk.report.render_html import (
    empty_state,
    esc,
    fmt_num,
    fmt_pct,
    fmt_signed,
    fmt_tstat,
    panel_head,
    panel_section,
)
from factordesk.report.schema import FactorReport
from factordesk.report.sections.global_exposure import GlobalExposure

PANEL_ID = "global-exposure"
TITLE = "Global exposure"
QUESTION = "How much of the return moved with world equities, which the Indian factors leave out?"
NOT_PROOF = (
    "ACWI is an ETF used as a stand-in for the MSCI ACWI index. A world beta is a co-movement, "
    "not proof of foreign holdings."
)
CLEAR_T = 1.96
"""|t| of the world beta read as clear in the outcome sentence (the section's own threshold)."""


def outcome_text(section: GlobalExposure) -> str | None:
    """The world beta and how far alpha moves when it is added (the dashboard's sentence)."""
    beta, without, with_ = section.beta, section.alpha_without_annual, section.alpha_with_annual
    if section.status != "ok" or beta is None or without is None or with_ is None:
        return None
    clear = section.beta_t is not None and abs(section.beta_t) >= CLEAR_T
    noise = "" if clear else " (could be noise)"
    return (
        f"World beta {fmt_signed(beta, 2)}{noise}; with it, alpha goes from {fmt_pct(without)} "
        f"to {fmt_pct(with_)} a year."
    )


def method_text(section: GlobalExposure) -> str:
    """How the section is computed, for the footnote."""
    unit = "days" if section.lagged else "months"
    timing = (
        "ACWI trades in New York after the NSE closes, so the world factor enters with its "
        "same-day and previous-day values and the world beta is their sum, with the standard "
        "error of the sum."
        if section.lagged
        else "On monthly data the world factor enters once, with its same-month value."
    )
    lags = "n/a" if section.hac_lags is None else str(section.hac_lags)
    return (
        f"The report's factor model is fitted twice on the same {unit}: alone, and with the world "
        "market added (the ACWI ETF's total return in the report's currency, minus the risk-free "
        f"rate). {timing} Standard errors are Newey-West with {lags} lags. A clear world beta "
        "(|t| of at least 1.96) that lowers alpha by 1 point a year or more puts a warning in "
        "the summary."
    )


def _rows(section: GlobalExposure) -> list[tuple[str, str, str]]:
    rows = [("World beta", fmt_signed(section.beta, 2), fmt_tstat(section.beta_t))]
    if section.lagged:
        rows.append(("Same day", fmt_signed(section.beta_same_day, 2), ""))
        rows.append(("Next day", fmt_signed(section.beta_next_day, 2), ""))
    rows += [
        (
            "Alpha a year, model alone",
            fmt_pct(section.alpha_without_annual),
            fmt_tstat(section.alpha_without_t),
        ),
        (
            "Alpha a year, with the world",
            fmt_pct(section.alpha_with_annual),
            fmt_tstat(section.alpha_with_t),
        ),
        ("R², model alone", fmt_num(section.r2_without, 3), ""),
        ("R², with the world", fmt_num(section.r2_with, 3), ""),
    ]
    return rows


def _table(section: GlobalExposure) -> str:
    label = "World beta and alpha without and with the world factor, on the same rows"
    body = "".join(
        f'<tr><th scope="row">{esc(name)}</th><td class="num">{esc(value)}</td>'
        f'<td class="num">{esc(t)}</td></tr>'
        for name, value, t in _rows(section)
    )
    return (
        f'<div class="scroll-x" tabindex="0" role="region" aria-label="{esc(label)}, scrolls '
        f'sideways"><table class="reg"><caption class="vh">{esc(label)}</caption><thead><tr>'
        '<th scope="col">Measure</th><th scope="col" class="num">Value</th>'
        f'<th scope="col" class="num">t</th></tr></thead><tbody>{body}</tbody></table></div>'
    )


def render_global_exposure_panel(report: FactorReport) -> str | None:
    """The panel's HTML, or ``None`` when the section was not computed."""
    section = report.global_exposure
    if section is None:
        return None
    head = panel_head(PANEL_ID, TITLE, QUESTION)
    if section.status != "ok":
        return panel_section(
            PANEL_ID,
            head,
            empty_state(
                section.reason or "The world factor could not be fitted for this range.",
                "The rest of the report is not affected.",
            ),
        )
    unit = "days" if section.lagged else "months"
    outcome = outcome_text(section)
    count = f"Fitted on {section.n_days:,} {unit}."
    body = (
        f'<p class="reading">{esc(outcome + " " + count if outcome else count)}</p>'
        + (
            f'<p class="reading"><strong>{esc(section.warning)}</strong></p>'
            if section.warning
            else ""
        )
        + _table(section)
        + f'<div class="foot"><p>{esc(NOT_PROOF)}</p><p>{esc(method_text(section))}</p></div>'
    )
    return panel_section(PANEL_ID, head, body)


register_panel("global_exposure", 506, render_global_exposure_panel)
