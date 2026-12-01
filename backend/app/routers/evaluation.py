"""
Evaluation router — /api/evaluation (Module 07: Category Separation Analysis)

Endpoints:
  POST   /api/evaluation/run                  — Run clustering & metrics (no save)
  POST   /api/evaluation/save                 — Run and persist evaluation experiment
  GET    /api/evaluation/experiments          — List saved evaluation experiments
  GET    /api/evaluation/experiments/{id}     — Get stored evaluation (no recompute)
  DELETE /api/evaluation/experiments/{id}     — Delete evaluation record only
"""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.schemas.evaluation import (
    DeleteEvaluationResponse,
    EvaluationExperimentSummary,
    EvaluationResult,
    EvaluationRunRequest,
)
from app.services import evaluation_service

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.post(
    "/run",
    response_model=EvaluationResult,
    summary="Compute category separation and clustering without saving",
)
async def run_evaluation(
    body: EvaluationRunRequest,
    db:   AsyncSession = Depends(get_db),
) -> EvaluationResult:
    try:
        return await evaluation_service.run_evaluation(body, db)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.post(
    "/save",
    response_model=EvaluationResult,
    status_code=status.HTTP_201_CREATED,
    summary="Compute and save an evaluation experiment",
)
async def save_evaluation(
    body: EvaluationRunRequest,
    db:   AsyncSession = Depends(get_db),
) -> EvaluationResult:
    try:
        return await evaluation_service.save_evaluation(body, db)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.get(
    "/experiments",
    response_model=list[EvaluationExperimentSummary],
    summary="List saved evaluation experiments",
)
async def list_evaluation_experiments(
    source_id:  str | None = Query(default=None, description="Filter by input_id"),
    input_type: str | None = Query(default=None, description="raw_dataset | processed_dataset"),
    algorithm:  str | None = Query(default=None, description="kmeans | agglomerative | dbscan"),
    db:         AsyncSession = Depends(get_db),
) -> list[EvaluationExperimentSummary]:
    return await evaluation_service.list_experiments(db, source_id, input_type, algorithm)


@router.get(
    "/experiments/{experiment_id}",
    response_model=EvaluationResult,
    summary="Get stored evaluation experiment without recomputation",
)
async def get_evaluation_experiment(
    experiment_id: str,
    db:            AsyncSession = Depends(get_db),
) -> EvaluationResult:
    try:
        return await evaluation_service.get_experiment(experiment_id, db)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/experiments/{experiment_id}",
    response_model=DeleteEvaluationResponse,
    summary="Delete an evaluation experiment",
)
async def delete_evaluation_experiment(
    experiment_id: str,
    db:            AsyncSession = Depends(get_db),
) -> DeleteEvaluationResponse:
    try:
        deleted_id = await evaluation_service.delete_experiment(experiment_id, db)
        return DeleteEvaluationResponse(
            deleted_id=deleted_id,
            message="Evaluation experiment deleted successfully.",
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
