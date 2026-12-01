"""
Research Insights router — /api/insights (Module 09, Phase 9B Step 1).

Read-only endpoint:
  GET /api/insights/dataset-profile
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.insights import DatasetProfileResponse, InputType
from app.services import insights_service

router = APIRouter(prefix="/api/insights", tags=["insights"])


@router.get(
    "/dataset-profile",
    response_model=DatasetProfileResponse,
    summary="Full-dataset read-only sensor, correlation, and quality profile",
)
async def get_dataset_profile(
    input_type: InputType = Query(
        ...,
        description="Input kind: 'raw_dataset' or 'processed_dataset'",
    ),
    input_id: str = Query(
        ...,
        min_length=1,
        description="Dataset UUID or ProcessedDataset UUID",
    ),
    corr_threshold: float = Query(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Absolute Pearson |r| threshold for flagging high linear correlation pairs",
    ),
    db: AsyncSession = Depends(get_db),
) -> DatasetProfileResponse:
    """
    Compute a full-dataset, read-only profile for a raw or processed dataset,
    preserving zero-variance channels and excluding metadata columns from all
    sensor statistics and correlation matrices.
    """
    try:
        return await insights_service.get_dataset_profile(
            input_type=input_type,
            input_id=input_id,
            corr_threshold=corr_threshold,
            db=db,
        )
    except (LookupError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
