"""
Message schemas for inter-agent communication.
All messages are Pydantic models — typed, validated, and serializable.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class CustomerContext(BaseModel):
    customer_id: str
    email: Optional[str] = None
    name: Optional[str] = None
    loyalty_tier: Optional[Literal["bronze", "silver", "gold", "platinum"]] = None
    account_age_days: Optional[int] = None
    lifetime_value_usd: Optional[float] = None


class PolicyViolation(BaseModel):
    rule_id: str
    rule_name: str
    description: str
    severity: Literal["block", "warn", "log"]


class AuditEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent: str
    action: str
    details: dict[str, Any] = Field(default_factory=dict)


class ActionResult(BaseModel):
    action_id: str = Field(default_factory=lambda: str(uuid4()))
    action_type: str
    success: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    tool_calls_made: int = 0


class CustomerProfile(BaseModel):
    customer_id: str
    name: Optional[str] = None
    email: Optional[str] = None
    loyalty_tier: Optional[str] = None
    purchase_count: int = 0
    total_spent_usd: float = 0.0
    previous_ticket_count: int = 0
    previous_refund_count: int = 0
    sentiment_history: list[str] = Field(default_factory=list)


class TicketClassification(BaseModel):
    ticket_id: str
    intent: Literal[
        "refund", "cancel", "tech_issue", "billing",
        "shipping", "general", "complaint",
    ]
    customer_id: str
    order_id: Optional[str] = None
    urgency: Literal["P1", "P2", "P3", "P4"]
    sentiment: Literal["angry", "frustrated", "neutral", "satisfied"]
    is_repeat: bool = False
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    raw_text: str
    classified_at: datetime = Field(default_factory=datetime.utcnow)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ResolutionPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: str(uuid4()))
    ticket_id: str
    workflow_id: str
    steps: list[str]
    requires_approval: bool = False
    estimated_tool_calls: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ActionApprovalRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    ticket_id: str
    action_type: str
    parameters: dict[str, Any]
    customer_context: CustomerContext
    reasoning: str
    requested_at: datetime = Field(default_factory=datetime.utcnow)


class PolicyVerdict(BaseModel):
    request_id: str
    ticket_id: str
    approved: bool
    violations: list[PolicyViolation] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    audit_entry: AuditEntry
    verdict_at: datetime = Field(default_factory=datetime.utcnow)


class EscalationPackage(BaseModel):
    ticket_id: str
    summary: str
    customer_profile: CustomerProfile
    actions_attempted: list[ActionResult] = Field(default_factory=list)
    escalation_reason: str
    suggested_next_steps: list[str] = Field(default_factory=list)
    target_team: Literal["billing", "technical", "manager", "legal"]
    escalated_at: datetime = Field(default_factory=datetime.utcnow)


class AuditRecord(BaseModel):
    record_id: str = Field(default_factory=lambda: str(uuid4()))
    ticket_id: str
    correlation_id: str
    event_type: str
    payload: dict[str, Any]
    recorded_at: datetime = Field(default_factory=datetime.utcnow)