"""
Redis Streams message bus.

How it works:
  1. Agents call bus.publish(stream_name, pydantic_model)
     → model is serialized to JSON → stored in Redis Stream

  2. Agents decorate handlers with @bus.subscribe(stream_name, ModelClass)
     → when a message arrives, JSON is deserialized back into the model
     → the handler coroutine is called with the typed object

  3. bus.start_consuming() runs the read loop forever (one task per stream).

Redis Stream concepts used here:
  - XADD   : append a message to a stream
  - XGROUP CREATE : create a consumer group (shared cursor across instances)
  - XREADGROUP : read new messages as part of a group (each message delivered once)
  - XACK   : acknowledge a message so Redis knows it was processed
  - XPENDING / XCLAIM : reclaim messages that were delivered but never acked
                        (handles crashed consumers)
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, TypeVar

import redis.asyncio as aioredis
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# How long (ms) XREADGROUP blocks waiting for new messages before looping.
# Lower = more responsive shutdown; higher = fewer Redis round-trips.
_BLOCK_MS = 1_000

# How many messages to fetch per XREADGROUP call.
_BATCH_SIZE = 10

# After this many ms without an ACK, a pending message is reclaimed.
_RECLAIM_IDLE_MS = 30_000


@dataclass
class _Handler:
    """One registered (schema, coroutine) pair for a stream."""
    schema: type[BaseModel]
    fn: Callable[..., Coroutine]


@dataclass
class _StreamState:
    """Runtime state for one subscribed stream."""
    stream: str
    group: str
    consumer: str
    handlers: list[_Handler] = field(default_factory=list)


class MessageBusError(Exception):
    """Raised for unrecoverable bus errors."""


class MessageBus:
    """
    Typed publish/subscribe over Redis Streams.

    Quick start
    -----------
    bus = MessageBus("redis://localhost:6379")
    await bus.connect()

    # --- publisher side ---
    await bus.publish("ticket.classified", my_classification_object)

    # --- subscriber side ---
    @bus.subscribe("ticket.classified", TicketClassification)
    async def handle_classification(msg: TicketClassification):
        print(msg.ticket_id, msg.urgency)

    await bus.start_consuming()   # runs forever; ctrl-c to stop
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        group: str = "orchestrator",
        consumer: str = "consumer-1",
    ) -> None:
        self._redis_url = redis_url
        self._group = group
        self._consumer = consumer
        self._client: aioredis.Redis | None = None
        # stream_name → _StreamState
        self._streams: dict[str, _StreamState] = {}
        self._running = False

    # ──────────────────────────────────────────────────────────────────────────
    # Connection
    # ──────────────────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Open the Redis connection and verify it with PING."""
        self._client = aioredis.from_url(self._redis_url, decode_responses=True)
        await self._client.ping()
        logger.info("MessageBus connected → %s", self._redis_url)

    async def disconnect(self) -> None:
        """Stop consuming and close the Redis connection."""
        self._running = False
        if self._client:
            await self._client.aclose()
            logger.info("MessageBus disconnected")

    def _require_client(self) -> aioredis.Redis:
        if self._client is None:
            raise MessageBusError("Call await bus.connect() before using the bus.")
        return self._client

    # ──────────────────────────────────────────────────────────────────────────
    # Publishing
    # ──────────────────────────────────────────────────────────────────────────

    async def publish(self, stream: str, message: BaseModel) -> str:
        """
        Serialize *message* to JSON and append it to *stream*.

        Returns the Redis message ID (e.g. "1703001234567-0").

        Example
        -------
        msg_id = await bus.publish("ticket.classified", classification)
        """
        client = self._require_client()

        # model_dump_json() → compact JSON string, handles datetimes / UUIDs
        payload = message.model_dump_json()

        # XADD stream * data <json>
        # The "*" tells Redis to auto-generate the message ID.
        msg_id: str = await client.xadd(stream, {"data": payload})

        logger.debug("PUBLISH  stream=%-30s  id=%s", stream, msg_id)
        return msg_id

    # ──────────────────────────────────────────────────────────────────────────
    # Subscribing
    # ──────────────────────────────────────────────────────────────────────────

    def subscribe(
        self, stream: str, schema: type[T]
    ) -> Callable[[Callable[[T], Coroutine]], Callable[[T], Coroutine]]:
        """
        Decorator: register *fn* as a handler for messages on *stream*.

        The handler receives a fully-validated Pydantic object.

        Example
        -------
        @bus.subscribe("ticket.classified", TicketClassification)
        async def handle(msg: TicketClassification):
            ...
        """
        def decorator(fn: Callable[[T], Coroutine]) -> Callable[[T], Coroutine]:
            state = self._streams.setdefault(
                stream,
                _StreamState(
                    stream=stream,
                    group=self._group,
                    consumer=self._consumer,
                ),
            )
            state.handlers.append(_Handler(schema=schema, fn=fn))
            logger.info(
                "SUBSCRIBE  stream=%-30s  handler=%s  schema=%s",
                stream, fn.__name__, schema.__name__,
            )
            return fn

        return decorator

    # ──────────────────────────────────────────────────────────────────────────
    # Consumer group setup
    # ──────────────────────────────────────────────────────────────────────────

    async def _ensure_group(self, state: _StreamState) -> None:
        """
        Create the consumer group if it doesn't exist.

        XGROUP CREATE stream group $ MKSTREAM
          - "$"       → only deliver messages added AFTER group creation
          - MKSTREAM  → create the stream if it doesn't exist yet
        """
        client = self._require_client()
        try:
            await client.xgroup_create(
                state.stream,
                state.group,
                id="$",
                mkstream=True,
            )
            logger.info(
                "Created consumer group '%s' on stream '%s'",
                state.group, state.stream,
            )
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" in str(exc):
                # Group already exists — that's fine.
                logger.debug(
                    "Consumer group '%s' already exists on '%s'",
                    state.group, state.stream,
                )
            else:
                raise

    # ──────────────────────────────────────────────────────────────────────────
    # Message dispatch
    # ──────────────────────────────────────────────────────────────────────────

    async def _dispatch(self, state: _StreamState, msg_id: str, data: str) -> None:
        """
        Deserialize *data* (JSON string) and call every registered handler.

        Steps:
          1. Parse JSON → dict
          2. For each handler: validate dict against handler's Pydantic schema
          3. Call the handler coroutine
          4. XACK the message (removes it from the Pending Entries List)

        If deserialization fails → log and XACK anyway (dead-letter candidate).
        If handler raises     → log and XACK (don't retry indefinitely).
        """
        client = self._require_client()

        raw: dict[str, Any]
        try:
            raw = json.loads(data)
        except json.JSONDecodeError:
            logger.error("BAD JSON on stream %s  id=%s  data=%r", state.stream, msg_id, data)
            await client.xack(state.stream, state.group, msg_id)
            return

        for handler in state.handlers:
            try:
                # Pydantic validation: unknown keys are ignored, missing required
                # fields raise ValidationError — caught below.
                typed_msg = handler.schema.model_validate(raw)
            except ValidationError as exc:
                logger.error(
                    "SCHEMA MISMATCH  stream=%s  id=%s  schema=%s\n%s",
                    state.stream, msg_id, handler.schema.__name__, exc,
                )
                continue

            try:
                await handler.fn(typed_msg)
                logger.debug(
                    "HANDLED  stream=%-30s  id=%s  handler=%s",
                    state.stream, msg_id, handler.fn.__name__,
                )
            except Exception:
                logger.exception(
                    "HANDLER ERROR  stream=%s  id=%s  handler=%s",
                    state.stream, msg_id, handler.fn.__name__,
                )

        # ACK after all handlers ran (success or logged failure).
        await client.xack(state.stream, state.group, msg_id)

    # ──────────────────────────────────────────────────────────────────────────
    # Pending message recovery
    # ──────────────────────────────────────────────────────────────────────────

    async def _recover_pending(self, state: _StreamState) -> None:
        """
        On startup, reclaim messages that were delivered to a (now-dead)
        consumer but never acknowledged.

        XPENDING stream group - + 100  → list up to 100 pending entries
        XCLAIM   stream group consumer idle_ms msg_id  → take ownership
        """
        client = self._require_client()

        try:
            pending = await client.xpending_range(
                state.stream, state.group,
                min="-", max="+", count=100,
            )
        except aioredis.ResponseError:
            return  # stream/group may not exist yet

        if not pending:
            return

        logger.info(
            "RECOVER  stream=%s  pending=%d messages", state.stream, len(pending)
        )

        for entry in pending:
            msg_id = entry["message_id"]
            idle_ms = entry.get("time_since_delivered", 0)
            if idle_ms < _RECLAIM_IDLE_MS:
                continue
            claimed = await client.xclaim(
                state.stream, state.group, state.consumer,
                min_idle_time=_RECLAIM_IDLE_MS, message_ids=[msg_id],
            )
            for reclaimed_id, fields in claimed:
                logger.info("RECLAIMED  stream=%s  id=%s", state.stream, reclaimed_id)
                await self._dispatch(state, reclaimed_id, fields.get("data", "{}"))

    # ──────────────────────────────────────────────────────────────────────────
    # Read loop (one per stream)
    # ──────────────────────────────────────────────────────────────────────────

    async def _read_loop(self, state: _StreamState) -> None:
        """
        Continuously read new messages from one stream using XREADGROUP.

        XREADGROUP GROUP group consumer COUNT n BLOCK ms STREAMS stream >
          - ">"  means "give me messages not yet delivered to any consumer"
          - BLOCK ms  → wait up to _BLOCK_MS milliseconds if the stream is empty
        """
        client = self._require_client()
        await self._ensure_group(state)
        await self._recover_pending(state)

        logger.info("START CONSUMING  stream=%s  group=%s", state.stream, state.group)

        while self._running:
            try:
                results = await client.xreadgroup(
                    groupname=state.group,
                    consumername=state.consumer,
                    streams={state.stream: ">"},
                    count=_BATCH_SIZE,
                    block=_BLOCK_MS,
                )
            except aioredis.ConnectionError:
                logger.warning("Redis connection lost, retrying in 2s…")
                await asyncio.sleep(2)
                continue
            except Exception:
                logger.exception("Unexpected error in read loop for %s", state.stream)
                await asyncio.sleep(1)
                continue

            if not results:
                continue  # timeout — loop and check self._running

            # results shape: [(stream_name, [(msg_id, {field: value}), ...])]
            for _stream_name, messages in results:
                for msg_id, fields in messages:
                    await self._dispatch(state, msg_id, fields.get("data", "{}"))

        logger.info("STOPPED CONSUMING  stream=%s", state.stream)

    # ──────────────────────────────────────────────────────────────────────────
    # Start / stop
    # ──────────────────────────────────────────────────────────────────────────

    async def start_consuming(self) -> None:
        """
        Launch one asyncio task per subscribed stream and wait until cancelled.

        Call this after registering all @bus.subscribe handlers.
        """
        if not self._streams:
            logger.warning("No subscriptions registered — nothing to consume.")
            return

        self._running = True
        tasks = [
            asyncio.create_task(self._read_loop(state), name=f"bus:{stream}")
            for stream, state in self._streams.items()
        ]
        logger.info("MessageBus consuming %d stream(s): %s", len(tasks), list(self._streams))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            self._running = False
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info("MessageBus consumer tasks cancelled cleanly.")

    # ──────────────────────────────────────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────────────────────────────────────

    async def stream_length(self, stream: str) -> int:
        """Return the current number of entries in *stream*."""
        client = self._require_client()
        return await client.xlen(stream)

    async def read_range(
        self,
        stream: str,
        start: str = "-",
        end: str = "+",
        count: int = 100,
    ) -> list[tuple[str, dict]]:
        """
        Read messages from *stream* in order (for debugging / replay).
        Returns list of (msg_id, fields) tuples.
        """
        client = self._require_client()
        return await client.xrange(stream, start, end, count=count)