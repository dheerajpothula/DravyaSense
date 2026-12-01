"""
Unified Experiment History router — /api/history (Module 08).

Endpoints:
  GET    /api/history/experiments               — Search, filter, sort & paginate history
  GET    /api/history/experiments/{history_id}  — Retrieve normalized detail + full result
  DELETE /api/history/experiments/{history_id}  — Safe delete (409 on snapshot dependency)
"""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.history import (
    DeleteHistoryResponse,
    HistorySortBy,
    SortOrder,
    UnifiedHistoryDetail,
    UnifiedHistoryListResponse,
)
from app.services import history_service
from app.services.history_service import DependencyConflictError

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get(
    "/experiments",
    response_model=UnifiedHistoryListResponse,
    summary="List unified experiment history across PCA, t-SNE, Comparison, and Evaluation",
)
async def list_history_experiments(
    search:            str | None       = Query(default=None, description="Case-insensitive search by name, dataset filename, or method"),
    experiment_type:   list[str] | None = Query(default=None, description="Filter by type(s): pca, tsne, comparison, evaluation"),
    source_dataset_id: str | None       = Query(default=None, description="Filter by raw source dataset UUID (resolved through processed datasets)"),
    input_type:        str | None       = Query(default=None, description="raw_dataset | processed_dataset"),
    date_from:         str | None       = Query(default=None, description="Inclusive start date/datetime (YYYY-MM-DD or ISO-8601, naive treated as UTC)"),
    date_to:           str | None       = Query(default=None, description="Inclusive end date/datetime (YYYY-MM-DD or ISO-8601, naive treated as UTC)"),
    sort_by:           HistorySortBy    = Query(default="created_at", description="created_at | name | dataset | experiment_type"),
    sort_order:        SortOrder        = Query(default="desc", description="asc | desc"),
    page:              int              = Query(default=1, ge=1),
    page_size:         int              = Query(default=20, ge=1, le=200),
    db:                AsyncSession     = Depends(get_db),
) -> UnifiedHistoryListResponse:
    try:
        return await history_service.list_history(
            db,
            search=search,
            experiment_type=experiment_type,
            source_dataset_id=source_dataset_id,
            input_type=input_type,
            date_from=date_from,
            date_to=date_to,
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            page_size=page_size,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/experiments/{history_id}",
    response_model=UnifiedHistoryDetail,
    summary="Inspect a stored experiment or snapshot without recomputation",
)
async def get_history_experiment(
    history_id: str,
    db:         AsyncSession = Depends(get_db),
) -> UnifiedHistoryDetail:
    try:
        return await history_service.get_history_detail(history_id, db)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.delete(
    "/experiments/{history_id}",
    response_model=DeleteHistoryResponse,
    summary="Safely delete an experiment or snapshot (blocks referenced PCA/t-SNE)",
)
async def delete_history_experiment(
    history_id: str,
    db:         AsyncSession = Depends(get_db),
) -> DeleteHistoryResponse:
    try:
        return await history_service.delete_history_item(history_id, db)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DependencyConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message":             str(exc),
                "history_id":          exc.history_id,
                "dependents_count":    len(exc.dependent_snapshots),
                "dependent_snapshots": exc.dependent_snapshots,
            },
        ) from exc
