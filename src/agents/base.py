#Base Agent with lifecycle hooks
"""
BaseAgent — the foundation class every agent inherits from.

Lifecycle:
    1. start()        → calls on_init(), then subscribes to the bus, then starts consuming
    2. on_init()      → override in subclass for agent-specific setup (load models, connect DBs)
    3. on_message()   → override in subclass — THIS is where agent logic lives
    4. on_shutdown()  → override in subclass for agent-specific cleanup
    5. stop()         → calls on_shutdown(), then disconnects from bus

Retry logic:
    If on_message() raises an exception, BaseAgent retries up to MAX_RETRIES times
    with exponential backoff before giving up and logging the failure.

Usage:
    class IntakeAgent(BaseAgent):
        async def on_init(self):
            self.classifier = load_model()

        async def on_message(self, msg: TicketClassification):
            result = await self.classifier.classify(msg)
            await self.bus.publish("ticket.classified", result)

        async def on_shutdown(self):
            self.classifier.unload()
"""
from __future__ import annotations

import asyncio
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from src.bus import MessageBus

logger = logging.getLogger(__name__)

# ── Retry configuration ───────────────────────────────────────────────────────
MAX_RETRIES = 3          # how many times to retry a failing on_message()
RETRY_BASE_DELAY = 0.5   # seconds — doubles on each retry (0.5 → 1.0 → 2.0)


class AgentError(Exception):
    """Raised when an agent fails after exhausting all retries."""


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the orchestrator.

    Subclasses must implement:
        - on_message(msg)  — handle one incoming message

    Subclasses may override:
        - on_init()        — setup before consuming starts
        - on_shutdown()    — cleanup after consuming stops
        - subscribe_to()   — return the (stream, schema) pairs to subscribe to
    """

    # Subclasses set these to declare what streams they listen to.
    # Format: list of (stream_name, PydanticSchema) tuples.
    # Example: [("ticket.classified", TicketClassification)]
    subscriptions: list[tuple[str, type[BaseModel]]] = []

    def __init__(
        self,
        name: str,
        bus: MessageBus | None = None,
        redis_url: str | None = None,
    ) -> None:
        """
        Args:
            name:      Human-readable agent name used in logs (e.g. "IntakeAgent")
            bus:       Existing MessageBus instance to reuse (useful for testing)
            redis_url: Redis URL — defaults to REDIS_URL env var or localhost
        """
        self.name = name
        self.logger = logging.getLogger(f"agent.{name.lower()}")

        # Use injected bus or create a new one
        self.bus = bus or MessageBus(
            redis_url=redis_url or os.getenv("REDIS_URL", "redis://localhost:6379"),
            group="orchestrator",
            consumer=name.lower(),
        )

        self._started = False

    # ──────────────────────────────────────────────────────────────────────────
    # Lifecycle hooks — override in subclasses
    # ──────────────────────────────────────────────────────────────────────────

    async def on_init(self) -> None:
        """
        Called once before the agent starts consuming messages.
        Override to load models, open DB connections, warm up caches, etc.
        """
        pass

    @abstractmethod
    async def on_message(self, msg: Any) -> None:
        """
        Called for every message this agent receives.
        THIS is where the agent's core logic lives.

        Args:
            msg: A validated Pydantic object matching the subscribed schema.

        Raises:
            Any exception — BaseAgent will retry up to MAX_RETRIES times.
        """

    async def on_shutdown(self) -> None:
        """
        Called once after the agent stops consuming.
        Override to close DB connections, flush buffers, release resources, etc.
        """
        pass

    # ──────────────────────────────────────────────────────────────────────────
    # Retry wrapper
    # ──────────────────────────────────────────────────────────────────────────

    async def _handle_with_retry(self, msg: Any) -> None:
        """
        Calls on_message(msg) with exponential backoff retry.

        Attempt 1: immediate
        Attempt 2: wait 0.5s
        Attempt 3: wait 1.0s
        After MAX_RETRIES failures: log error, give up (don't crash the agent)
        """
        last_exc: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                await self.on_message(msg)
                return  # success — exit retry loop

            except Exception as exc:
                last_exc = exc
                delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))

                if attempt < MAX_RETRIES:
                    self.logger.warning(
                        "[%s] on_message failed (attempt %d/%d) — retrying in %.1fs | %s: %s",
                        self.name, attempt, MAX_RETRIES, delay,
                        type(exc).__name__, exc,
                    )
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(
                        "[%s] on_message failed after %d attempts — giving up | %s: %s",
                        self.name, MAX_RETRIES,
                        type(exc).__name__, exc,
                        exc_info=True,
                    )

    # ──────────────────────────────────────────────────────────────────────────
    # Start / stop
    # ──────────────────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Full startup sequence:
          1. Connect to Redis
          2. Call on_init() for agent-specific setup
          3. Register subscriptions on the message bus
          4. Start consuming messages (runs until stop() is called)
        """
        self.logger.info("[%s] Starting up…", self.name)

        # Step 1 — connect to Redis
        await self.bus.connect()
        self.logger.info("[%s] Connected to Redis", self.name)

        # Step 2 — agent-specific init
        await self.on_init()
        self.logger.info("[%s] Initialised", self.name)

        # Step 3 — register all subscriptions declared in the subclass
        if not self.subscriptions:
            self.logger.warning(
                "[%s] No subscriptions defined — agent will not receive any messages. "
                "Set the `subscriptions` class variable.",
                self.name,
            )
        else:
            for stream, schema in self.subscriptions:
                # Wrap on_message with retry logic and register on the bus
                async def _handler(msg: Any, _schema=schema) -> None:
                    await self._handle_with_retry(msg)

                # Give the handler a meaningful name for logs
                _handler.__name__ = f"{self.name}.handle_{schema.__name__}"

                self.bus.subscribe(stream, schema)(_handler)
                self.logger.info(
                    "[%s] Subscribed to stream '%s' with schema '%s'",
                    self.name, stream, schema.__name__,
                )

        # Step 4 — start consuming (blocks until stop() is called)
        self._started = True
        self.logger.info("[%s] Now consuming messages…", self.name)
        await self.bus.start_consuming()

    async def stop(self) -> None:
        """
        Graceful shutdown sequence:
          1. Call on_shutdown() for agent-specific cleanup
          2. Disconnect from Redis
        """
        self.logger.info("[%s] Shutting down…", self.name)

        # Step 1 — agent-specific cleanup
        await self.on_shutdown()

        # Step 2 — disconnect from Redis
        await self.bus.disconnect()

        self._started = False
        self.logger.info("[%s] Shutdown complete", self.name)

    # ──────────────────────────────────────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        """True if the agent has been started and not yet stopped."""
        return self._started

    def __repr__(self) -> str:
        status = "running" if self._started else "stopped"
        return f"<{self.__class__.__name__} name={self.name!r} status={status}>"