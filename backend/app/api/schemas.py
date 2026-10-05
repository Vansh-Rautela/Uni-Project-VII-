"""Request and response bodies for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.agents.contracts import Citation, NLPAnalysis, RoutingPlan, VerificationReport
from app.graph.state import TraceEvent


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str | None = Field(default=None, max_length=120)
    timezone: str = "Asia/Kolkata"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: uuid.UUID
    email: str


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str | None
    timezone: str
    created_at: datetime
    last_active_at: datetime


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    request_id: str
    session_id: uuid.UUID
    response: str
    citations: list[Citation]
    clarification_question: str | None = None
    declined: bool = False
    trace_url: str


class TraceResponse(BaseModel):
    """Everything needed to reconstruct a response (Section 15)."""

    request_id: str
    session_id: uuid.UUID | None
    raw_input: str
    final_response: str | None
    nlp_analysis: NLPAnalysis | None = None
    routing_plan: RoutingPlan | None = None
    verification_report: VerificationReport | None = None
    events: list[TraceEvent]
    tool_calls: list[dict[str, Any]]
    config_snapshot: dict[str, Any]
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    created_at: datetime


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    suffix: str
    byte_size: int
    page_count: int | None
    status: str
    error: str | None
    created_at: datetime


class UploadResponse(BaseModel):
    document: DocumentResponse
    chunks: int


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    notes: str | None
    status: str
    priority: str
    due_at: datetime | None
    source_document_id: uuid.UUID | None
    source_chunk_id: uuid.UUID | None
    created_at: datetime


class MemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    content: str
    mem_type: str
    confidence: float
    created_at: datetime
    #: Provenance. "Why do you think that?" has to be answerable.
    source_session_id: uuid.UUID | None = None
    source_message_id: uuid.UUID | None = None
    last_used_at: datetime | None = None
