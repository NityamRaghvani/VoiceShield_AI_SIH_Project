"""Report download routes."""
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

from app.core.exceptions import AnalysisNotFoundError
from app.services.report_service import get_report, render_html_report


router = APIRouter(tags=["reports"])


@router.get("/api/report/export", response_model=None)
def export_report(analysis_id: str = Query(...), format: str = Query("json")) -> JSONResponse | HTMLResponse:
    try:
        data = get_report(analysis_id)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if format.lower() == "html":
        return HTMLResponse(content=render_html_report(data, analysis_id))
    return JSONResponse(content=data)
