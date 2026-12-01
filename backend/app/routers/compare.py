"""
Comparison snapshot router — /api/compare

Endpoints:
  POST   /api/compare/snapshots                — Save a comparison snapshot
  GET    /api/compare/snapshots                — List saved comparison snapshots
  GET    /api/compare/snapshots/{snapshot_id}  — Reopen a snapshot (no recomputation)
  DELETE /api/compare/snapshots/{snapshot_id}  — Delete snapshot only
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.compare import (
    CompareSnapshotCreateRequest,
    CompareSnapshotDetail,
    CompareSnapshotSummary,
    DeleteSnapshotResponse,
)
from app.services import compare_service

router = APIRouter(prefix="/api/compare", tags=["compare"])


@router.post(
    "/snapshots",
    response_model=CompareSnapshotDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Save a comparison snapshot",
)
async def save_comparison_snapshot(
    body: CompareSnapshotCreateRequest,
    db:   AsyncSession = Depends(get_db),
) -> CompareSnapshotDetail:
    """
    Persist a comparison snapshot referencing completed PCA and t-SNE
    experiments after validating sample-level alignment.
    """
    try:
        return await compare_service.save_snapshot(body, db)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.get(
    "/snapshots",
    response_model=list[CompareSnapshotSummary],
    summary="List saved comparison snapshots",
)
async def list_comparison_snapshots(
    db: AsyncSession = Depends(get_db),
) -> list[CompareSnapshotSummary]:
    """List saved comparison snapshots ordered most recent first."""
    return await compare_service.list_snapshots(db)


@router.get(
    "/snapshots/{snapshot_id}",
    response_model=CompareSnapshotDetail,
    summary="Reopen a saved comparison snapshot",
)
async def get_comparison_snapshot(
    snapshot_id: str,
    db:          AsyncSession = Depends(get_db),
) -> CompareSnapshotDetail:
    """
    Retrieve a saved comparison snapshot by loading its referenced PCA and
    t-SNE experiments from persistence without rerunning either algorithm.
    """
    try:
        return await compare_service.get_snapshot(snapshot_id, db)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.delete(
    "/snapshots/{snapshot_id}",
    response_model=DeleteSnapshotResponse,
    summary="Delete a comparison snapshot",
)
async def delete_comparison_snapshot(
    snapshot_id: str,
    db:          AsyncSession = Depends(get_db),
) -> DeleteSnapshotResponse:
    """
    Delete a saved comparison snapshot record.
    Associated PCA/t-SNE experiments and source datasets are unaffected.
    """
    try:
        deleted_id = await compare_service.delete_snapshot(snapshot_id, db)
        return DeleteSnapshotResponse(
            deleted_id=deleted_id,
            message="Comparison snapshot deleted successfully.",
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
