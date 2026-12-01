"""AI Energy Copilot conversational endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.db.repositories import get_copilot_history, get_dataset_or_none
from backend.db.session import get_db
from backend.schemas.phase4 import CopilotAskRequest, CopilotMessageOut
from backend.services.copilot_service import ask_copilot

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["AI Energy Copilot"],
    dependencies=[Depends(get_current_user)],
)


@router.post("/{dataset_id}/copilot/ask", response_model=CopilotMessageOut)
def post_copilot_question(
    dataset_id: int,
    payload: CopilotAskRequest,
    db: Session = Depends(get_db),
) -> CopilotMessageOut:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    msg = ask_copilot(db, ds, payload.question)
    return CopilotMessageOut(
        id=msg.id,
        role=msg.role,
        content=msg.content,
        citations=msg.citations_json or [],
        structured_data=msg.structured_data_json or {},
        created_at=msg.created_at,
    )


@router.get("/{dataset_id}/copilot/history", response_model=List[CopilotMessageOut])
def get_copilot_messages(
    dataset_id: int, db: Session = Depends(get_db)
) -> List[CopilotMessageOut]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    rows = get_copilot_history(db, dataset_id)
    return [
        CopilotMessageOut(
            id=r.id,
            role=r.role,
            content=r.content,
            citations=r.citations_json or [],
            structured_data=r.structured_data_json or {},
            created_at=r.created_at,
        )
        for r in rows
    ]
