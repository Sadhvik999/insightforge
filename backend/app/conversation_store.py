import os
import secrets
import threading
import time
import uuid
import pandas as pd


DEFAULT_CONVERSATION_TTL_SECONDS = 3600
DEFAULT_MAX_CONVERSATIONS = 200

# In-memory storage for active conversations.
CONVERSATIONS = {}
_CONVERSATION_LOCK = threading.RLock()


class ConversationOwnershipError(PermissionError):
    """Raised when a caller attempts to access a conversation owned by another session."""


class ConversationCapacityError(RuntimeError):
    """Raised when active conversation storage reaches its configured capacity."""


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
        return value if value > 0 else default
    except ValueError:
        return default


def get_conversation_ttl() -> int:
    """Return configured conversation inactivity TTL in seconds (default: 3600)."""
    return _read_positive_int_env("INSIGHTFORGE_CONVERSATION_TTL", DEFAULT_CONVERSATION_TTL_SECONDS)


def get_max_conversations() -> int:
    """Return configured maximum number of active conversations (default: 200)."""
    return _read_positive_int_env("INSIGHTFORGE_MAX_CONVERSATIONS", DEFAULT_MAX_CONVERSATIONS)


def cleanup_expired_conversations(max_age_seconds: int | None = None) -> int:
    """
    Purge conversations inactive longer than their TTL or max_age_seconds,
    releasing their stored DataFrames and message histories. Thread-safe.
    """
    effective_max_age = get_conversation_ttl() if max_age_seconds is None else max_age_seconds
    now = time.time()
    with _CONVERSATION_LOCK:
        expired_ids = [
            c_id for c_id, conv in list(CONVERSATIONS.items())
            if now - conv.get("last_active", conv.get("created_at", now)) > conv.get("ttl", effective_max_age)
        ]
        for c_id in expired_ids:
            CONVERSATIONS.pop(c_id, None)
        return len(expired_ids)


def _verify_owner(conversation, owner_session_id):
    """
    Verify caller ownership of a conversation using constant-time comparison.
    When a conversation has an owner_session_id, callers must supply a matching token.
    Unowned conversations cannot be accessed with a supplied session token.
    """
    stored_owner = conversation.get("owner_session_id")
    if stored_owner is None and owner_session_id is None:
        return

    if (
        not isinstance(stored_owner, str)
        or not isinstance(owner_session_id, str)
        or not stored_owner
        or not owner_session_id
        or not secrets.compare_digest(stored_owner, owner_session_id)
    ):
        raise ConversationOwnershipError("Access denied for this conversation.")


def create_conversation(df, owner_session_id=None, ttl_seconds: int | None = None):
    """
    Create a new conversation and store its dataset, owner session ID, and TTL metadata.
    Purges expired conversations first and rejects new conversations when at capacity
    without evicting active conversations belonging to any session.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Dataset must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot create a conversation with an empty dataset.")

    owner = None
    if owner_session_id is not None:
        if not isinstance(owner_session_id, str) or not owner_session_id.strip():
            raise ValueError("owner_session_id must be a non-empty string.")
        owner = owner_session_id.strip()

    effective_ttl = get_conversation_ttl() if ttl_seconds is None else ttl_seconds
    max_conversations = get_max_conversations()
    now = time.time()
    conversation_id = str(uuid.uuid4())

    with _CONVERSATION_LOCK:
        cleanup_expired_conversations()
        if len(CONVERSATIONS) >= max_conversations:
            raise ConversationCapacityError(
                "Server conversation capacity reached. Please try again later."
            )
        CONVERSATIONS[conversation_id] = {
            "df": df.copy(),
            "messages": [],
            "owner_session_id": owner,
            "created_at": now,
            "last_active": now,
            "ttl": effective_ttl,
        }

    return conversation_id


def get_conversation(conversation_id, owner_session_id=None):
    """
    Retrieve an existing, unexpired conversation after verifying ownership.
    Refreshes last_active only on successful verified access.
    """
    with _CONVERSATION_LOCK:
        cleanup_expired_conversations()
        conversation = CONVERSATIONS.get(conversation_id)

        if conversation is None:
            raise ValueError("Conversation not found.")

        _verify_owner(conversation, owner_session_id)
        conversation["last_active"] = time.time()
        return conversation


def update_conversation(conversation_id, messages, owner_session_id=None):
    """
    Update the conversation's message history after verifying ownership.
    Refreshes last_active on successful update.
    """
    with _CONVERSATION_LOCK:
        conversation = get_conversation(conversation_id, owner_session_id=owner_session_id)

        if not isinstance(messages, list):
            raise ValueError("Conversation messages must be a list.")

        conversation["messages"] = messages
        conversation["last_active"] = time.time()


def delete_conversation(conversation_id, owner_session_id=None):
    """
    Delete a conversation and its stored dataset after verifying ownership.
    """
    with _CONVERSATION_LOCK:
        get_conversation(conversation_id, owner_session_id=owner_session_id)
        del CONVERSATIONS[conversation_id]
