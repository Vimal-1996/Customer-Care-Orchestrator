"""
IntakeAgent — built with LangGraph.

The classification pipeline is modelled as a LangGraph StateGraph.
Each step is a node. State flows through every node as IntakeState.

Graph:
  call_claude          ← calls Claude Haiku with the classification prompt
       ↓
  parse_response       ← parses JSON from Claude's response
       ↓
  detect_repeat        ← checks if customer has contacted us about same issue before
       ↓
  build_classification ← assembles the validated TicketClassification object
       ↓
  publish_result       ← publishes TicketClassification to Redis Streams bus
       ↓
      END

Redis Streams (message bus) is kept for agent-to-agent communication:
  Subscribes to : "ticket.raw"         (RawTicket arrives here from the API)
  Publishes to  : "ticket.classified"  (TicketClassification goes here for ResolutionAgent)
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from src.bus import MessageBus
from src.schemas import TicketClassification

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# RawTicket — what arrives on "ticket.raw" stream from the API layer
# ─────────────────────────────────────────────────────────────────────────────

class RawTicket(BaseModel):
    ticket_id: str = Field(default_factory=lambda: str(uuid4()))
    customer_id: str
    raw_text: str
    channel: str = "unknown"
    received_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# IntakeState — shared state that flows through every graph node
#
# LangGraph passes the full state into each node.
# Each node returns a dict of only the fields it changed.
# LangGraph merges those updates back into state automatically.
# ─────────────────────────────────────────────────────────────────────────────

class IntakeState(TypedDict, total=False):
    # Input (set once at graph entry)
    ticket_id: str
    customer_id: str
    raw_text: str
    channel: str

    # Intermediate (filled by nodes as the graph runs)
    claude_response: str                 # raw text back from Claude Haiku
    parsed: dict[str, Any]               # parsed JSON dict from Claude
    is_repeat: bool                      # repeat contact detection result

    # Output
    classification: Optional[TicketClassification]
    error: Optional[str]                 # set if a node fails


# ─────────────────────────────────────────────────────────────────────────────
# Classification prompt
# ─────────────────────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """\
You are a customer support ticket classifier. Analyze the ticket below and return a JSON object.

TICKET:
\"\"\"
{raw_text}
\"\"\"

CUSTOMER ID: {customer_id}

Return ONLY a JSON object with these exact fields — no explanation, no markdown:

{{
  "intent": one of ["refund", "cancel", "tech_issue", "billing", "shipping", "general", "complaint"],
  "urgency": one of ["P1", "P2", "P3", "P4"],
  "sentiment": one of ["angry", "frustrated", "neutral", "satisfied"],
  "order_id": string or null,
  "extracted_entities": {{
    "product_name": string or null,
    "dates_mentioned": list of strings,
    "amount_mentioned": string or null,
    "other": {{}}
  }},
  "confidence": float between 0.0 and 1.0
}}

URGENCY RULES:
  P1 = account locked, fraud, data breach, service completely down
  P2 = cannot complete purchase, payment failed, order not delivered after 2+ weeks
  P3 = standard refund / return / cancellation / general questions
  P4 = low-priority feedback, feature requests, minor questions

SENTIMENT RULES:
  angry      = hostile language, threats, all-caps, profanity
  frustrated = complaints, repeated contact, expresses disappointment
  neutral    = factual, polite, no strong emotion
  satisfied  = positive tone, compliments, minor request
"""


# ─────────────────────────────────────────────────────────────────────────────
# IntakeAgent
# ─────────────────────────────────────────────────────────────────────────────

class IntakeAgent:
    """
    Classifies raw support tickets using a LangGraph pipeline.
    Publishes results to the Redis Streams message bus.

    Usage:
        agent = IntakeAgent()
        await agent.start()   # connects to Redis, starts consuming "ticket.raw"
        await agent.stop()    # graceful shutdown
    """

    def __init__(
        self,
        bus: MessageBus | None = None,
        api_key: str | None = None,
        redis_url: str | None = None,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._bus = bus or MessageBus(
            redis_url=redis_url or os.getenv("REDIS_URL", "redis://localhost:6379"),
            group="orchestrator",
            consumer="intake-agent",
        )

        # In-memory repeat-contact store: customer_id → set of intents seen
        # Production: replace with Redis SET or Postgres query
        self._recent_intents: dict[str, set[str]] = {}

        # Set in start()
        self._llm: ChatOpenAI | None = None
        self._graph = None

    # ─────────────────────────────────────────────────────────────────────────
    # Graph nodes
    #
    # Each node receives the full IntakeState and returns a partial update dict.
    # LangGraph merges the returned dict back into state before calling next node.
    # ─────────────────────────────────────────────────────────────────────────

    async def _node_call_claude(self, state: IntakeState) -> dict:
        """
        Node 1 — send the raw ticket text to Claude Haiku for classification.
        Writes: claude_response
        """
        logger.info("[IntakeAgent] node=call_claude  ticket_id=%s", state["ticket_id"])

        prompt = CLASSIFICATION_PROMPT.format(
            raw_text=state["raw_text"],
            customer_id=state["customer_id"],
        )

        response = await self._llm.ainvoke([HumanMessage(content=prompt)])
        return {"claude_response": response.content}

    def _node_parse_response(self, state: IntakeState) -> dict:
        """
        Node 2 — parse the JSON response from Claude.
        Strips markdown code fences if Claude wrapped the JSON in them.
        Falls back to safe defaults if JSON is malformed.
        Writes: parsed
        """
        logger.info("[IntakeAgent] node=parse_response  ticket_id=%s", state["ticket_id"])

        text = state["claude_response"].strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.error(
                "[IntakeAgent] JSON parse failed for ticket_id=%s — using defaults",
                state["ticket_id"],
            )
            parsed = {}

        # Fill any missing fields with safe defaults
        parsed.setdefault("intent", "general")
        parsed.setdefault("urgency", "P3")
        parsed.setdefault("sentiment", "neutral")
        parsed.setdefault("order_id", None)
        parsed.setdefault("extracted_entities", {})
        parsed.setdefault("confidence", 0.0 if not parsed else 1.0)
        parsed["confidence"] = max(0.0, min(1.0, float(parsed["confidence"])))

        return {"parsed": parsed}

    def _node_detect_repeat(self, state: IntakeState) -> dict:
        """
        Node 3 — check if this customer already contacted us about the same intent.
        Marks the intent as seen for future checks.
        Writes: is_repeat
        """
        logger.info("[IntakeAgent] node=detect_repeat  ticket_id=%s", state["ticket_id"])

        customer_id = state["customer_id"]
        intent = state["parsed"]["intent"]

        seen = self._recent_intents.setdefault(customer_id, set())
        is_repeat = intent in seen
        seen.add(intent)

        return {"is_repeat": is_repeat}

    def _node_build_classification(self, state: IntakeState) -> dict:
        """
        Node 4 — assemble the validated TicketClassification Pydantic object
        from the parsed Claude output and the repeat-contact flag.
        Writes: classification
        """
        logger.info("[IntakeAgent] node=build_classification  ticket_id=%s", state["ticket_id"])

        parsed = state["parsed"]

        classification = TicketClassification(
            ticket_id=state["ticket_id"],
            customer_id=state["customer_id"],
            raw_text=state["raw_text"],
            intent=parsed["intent"],
            urgency=parsed["urgency"],
            sentiment=parsed["sentiment"],
            order_id=parsed.get("order_id"),
            is_repeat=state.get("is_repeat", False),
            extracted_entities=parsed.get("extracted_entities", {}),
            confidence=parsed["confidence"],
        )

        logger.info(
            "[IntakeAgent] classified  ticket_id=%s  intent=%s  urgency=%s  sentiment=%s  repeat=%s",
            classification.ticket_id,
            classification.intent,
            classification.urgency,
            classification.sentiment,
            classification.is_repeat,
        )

        return {"classification": classification}

    async def _node_publish_result(self, state: IntakeState) -> dict:
        """
        Node 5 — publish the TicketClassification to the Redis Streams message bus.
        The ResolutionAgent subscribes to "ticket.classified" and picks it up from there.
        Writes: nothing (side effect only)
        """
        logger.info("[IntakeAgent] node=publish_result  ticket_id=%s", state["ticket_id"])

        await self._bus.publish("ticket.classified", state["classification"])

        logger.info(
            "[IntakeAgent] published to ticket.classified  ticket_id=%s",
            state["classification"].ticket_id,
        )
        return {}

    # ─────────────────────────────────────────────────────────────────────────
    # Graph construction
    # ─────────────────────────────────────────────────────────────────────────

    def _build_graph(self):
        """
        Wire the five nodes into a straight pipeline using LangGraph StateGraph.

        call_claude → parse_response → detect_repeat → build_classification → publish_result → END
        """
        graph = StateGraph(IntakeState)

        # Register nodes
        graph.add_node("call_claude",          self._node_call_claude)
        graph.add_node("parse_response",       self._node_parse_response)
        graph.add_node("detect_repeat",        self._node_detect_repeat)
        graph.add_node("build_classification", self._node_build_classification)
        graph.add_node("publish_result",       self._node_publish_result)

        # Wire edges
        graph.set_entry_point("call_claude")
        graph.add_edge("call_claude",          "parse_response")
        graph.add_edge("parse_response",       "detect_repeat")
        graph.add_edge("detect_repeat",        "build_classification")
        graph.add_edge("build_classification", "publish_result")
        graph.add_edge("publish_result",       END)

        return graph.compile()

    # ─────────────────────────────────────────────────────────────────────────
    # Message handler — called by the Redis Streams bus for each RawTicket
    # ─────────────────────────────────────────────────────────────────────────

    async def _handle_raw_ticket(self, msg: RawTicket) -> None:
        """
        Entry point for each incoming ticket.
        Builds the initial IntakeState and runs the full LangGraph pipeline.
        """
        initial_state: IntakeState = {
            "ticket_id":   msg.ticket_id,
            "customer_id": msg.customer_id,
            "raw_text":    msg.raw_text,
            "channel":     msg.channel,
        }

        await self._graph.ainvoke(initial_state)

    # ─────────────────────────────────────────────────────────────────────────
    # Start / stop
    # ─────────────────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Full startup sequence:
          1. Validate API key
          2. Initialize Claude Haiku LLM client
          3. Compile the LangGraph pipeline
          4. Connect to Redis Streams bus
          5. Subscribe to "ticket.raw"
          6. Start consuming (blocks until stop() is called)
        """
        if not self._api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. "
                "Export it as an environment variable or pass api_key= to IntakeAgent()."
            )

        # Step 2 — LLM (gpt-4o-mini: fast + cheap, ideal for classification)
        self._llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=self._api_key,
            max_tokens=512,
        )
        logger.info("[IntakeAgent] LLM client ready (gpt-4o-mini)")

        # Step 3 — compile the LangGraph pipeline
        self._graph = self._build_graph()
        logger.info("[IntakeAgent] LangGraph pipeline compiled — nodes: %s",
                    ["call_claude", "parse_response", "detect_repeat",
                     "build_classification", "publish_result"])

        # Step 4 — connect to Redis
        await self._bus.connect()
        logger.info("[IntakeAgent] Connected to Redis")

        # Step 5 — register the handler for incoming raw tickets
        self._bus.subscribe("ticket.raw", RawTicket)(self._handle_raw_ticket)
        logger.info("[IntakeAgent] Subscribed to stream 'ticket.raw'")

        # Step 6 — start consuming (runs forever)
        logger.info("[IntakeAgent] Now consuming messages…")
        await self._bus.start_consuming()

    async def stop(self) -> None:
        """Graceful shutdown — disconnect from Redis."""
        await self._bus.disconnect()
        logger.info("[IntakeAgent] Shutdown complete")