"""Message bus package — exports MessageBus and a shared singleton."""
from .message_bus import MessageBus, MessageBusError

# Module-level singleton — import and use directly in agents.
# Initialize it once in your app startup:
#   from src.bus import bus
#   await bus.connect()
bus = MessageBus()

__all__ = ["MessageBus", "MessageBusError", "bus"]