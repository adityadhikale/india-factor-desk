"""``GET /api/validation``: the public validation page's live checks (``api.validation_checks``).

The checks need statsmodels, which the server does not load at start (``cli`` test of the
statistics stack), so the checks module is imported on the first request only.
"""

from __future__ import annotations

from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, Request

from factordesk.api.service import ReportService, get_report_service
from factordesk.report.schema import ValidationReport

router = APIRouter(prefix="/api")


class Validator(Protocol):
    """What the route needs of ``validation_checks.ValidationService`` (imported on first use)."""

    async def report(self) -> ValidationReport: ...


def get_validation_service(
    request: Request, reports: Annotated[ReportService, Depends(get_report_service)]
) -> Validator:
    """The app's one ``ValidationService``, made on first use (it keeps the day's answer)."""
    service: Validator | None = getattr(request.app.state, "validation_service", None)
    if service is None:
        from factordesk.api.validation_checks import ValidationService

        service = ValidationService(reports)
        request.app.state.validation_service = service
    return service


@router.get("/validation")
async def get_validation(
    service: Annotated[Validator, Depends(get_validation_service)],
) -> ValidationReport:
    """The validation page's checks, run on live data once a day (see ``analytics.validation``).

    A check that cannot run today (a data source down) is ``unavailable`` with the reason; the
    others still run.
    """
    return await service.report()
