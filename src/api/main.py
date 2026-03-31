from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.bus import MessageBus
from src.agents.intake import RawTicket

logger = logging.getLogger(__name__)


class TicketRequest(BaseModel):
    """
    What the client sends to POST /tickets.
    customer_id and raw_text are required.
    Everything else is optional metadata.
    """
    customer_id: str
    raw_text: str
    channel: str = "api"
    metadata: dict[str, Any] = Field(default_factory=dict)


class TicketResponse(BaseModel):
    """
    What the client gets back from POST /tickets.
    The ticket has been accepted and queued — not yet classified.
    """
    ticket_id: str
    customer_id: str
    status: str = "queued"
    message: str = "Ticket received and queued for classification."
    queued_at: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    status: str
    redis: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on FastAPI startup and shutdown.
    Connects the message bus to Redis when the server starts,
    disconnects cleanly when it stops.
    """
    logger.info("API starting up — connecting to Redis…")
    await app.state.bus.connect()
    logger.info("API ready")

    yield  # server runs here

    logger.info("API shutting down — disconnecting from Redis…")
    await app.state.bus.disconnect()
    logger.info("API shutdown complete")

def create_app(bus: MessageBus | None = None) -> FastAPI:
    app = FastAPI(
        title="Adaptive Customer Support Orchestrator",
        description="Ingests support tickets and routes them through the multi-agent pipeline.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Attach the message bus to app state so all routes can access it
    app.state.bus = bus or MessageBus(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
        group="api",
        consumer="api-producer",
    )
    return app

app = create_app()
@app.post(
    "/tickets",
    response_model=TicketResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a support ticket",
    description=(
        "Accepts a raw support ticket and publishes it to the processing pipeline. "
        "Returns immediately with a ticket_id — classification happens asynchronously."
    ),
)
async def create_ticket(request: TicketRequest) -> TicketResponse:
    """
    POST /tickets

    Accepts a raw ticket from the client, wraps it in a RawTicket,
    and publishes it to the Redis Stream 'ticket.raw'.

    The IntakeAgent picks it up asynchronously and classifies it.
    The client can poll GET /tickets/{ticket_id} for the result.

    Returns 202 Accepted — the ticket is queued, not yet processed.
    """
    # Validate input
    if not request.raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="raw_text cannot be empty.",
        )

    if not request.customer_id.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="customer_id cannot be empty.",
        )

    # Build the RawTicket
    ticket = RawTicket(
        ticket_id=str(uuid4()),
        customer_id=request.customer_id.strip(),
        raw_text=request.raw_text.strip(),
        channel=request.channel,
        metadata=request.metadata,
    )

    # Publish to Redis Streams — IntakeAgent will pick this up
    try:
        msg_id = await app.state.bus.publish("ticket.raw", ticket)
        logger.info(
            "POST /tickets  ticket_id=%s  customer_id=%s  redis_msg_id=%s",
            ticket.ticket_id, ticket.customer_id, msg_id,
        )
    except Exception as exc:
        logger.exception("Failed to publish ticket to Redis: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to queue ticket. Please try again.",
        )

    return TicketResponse(
        ticket_id=ticket.ticket_id,
        customer_id=ticket.customer_id,
    )


app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the health status of the API and its Redis connection.",
)


async def health_check() -> HealthResponse:
    """
    GET /health

    Pings Redis to verify connectivity.
    Returns 200 if everything is healthy, 503 if Redis is unreachable.
    """
    try:
        await app.state.bus._require_client().ping()
        redis_status = "ok"
    except Exception:
        redis_status = "unreachable"

    if redis_status != "ok":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is unreachable.",
        )

    return HealthResponse(status="ok", redis=redis_status)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )