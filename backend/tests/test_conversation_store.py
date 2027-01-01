
import threading
import time
import pandas as pd
import pytest

from app.conversation_store import (
    CONVERSATIONS,
    ConversationCapacityError,
    ConversationOwnershipError,
    cleanup_expired_conversations,
    create_conversation,
    get_conversation,
    update_conversation,
    delete_conversation
)


@pytest.fixture(autouse=True)
def clear_conversations():
    CONVERSATIONS.clear()
    yield
    CONVERSATIONS.clear()


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "City": ["Delhi", "Mumbai", "Delhi"],
        "Sales": [500, 800, 700]
    })


def test_create_conversation(sample_df):
    conversation_id = create_conversation(sample_df)

    assert conversation_id in CONVERSATIONS
    assert isinstance(conversation_id, str)
    assert CONVERSATIONS[conversation_id]["messages"] == []
    pd.testing.assert_frame_equal(
        CONVERSATIONS[conversation_id]["df"],
        sample_df
    )


def test_conversations_have_unique_ids(sample_df):
    first_id = create_conversation(sample_df)
    second_id = create_conversation(sample_df)

    assert first_id != second_id


def test_get_conversation(sample_df):
    conversation_id = create_conversation(sample_df)

    conversation = get_conversation(conversation_id)

    assert "df" in conversation
    assert "messages" in conversation


def test_get_unknown_conversation():
    with pytest.raises(ValueError, match="Conversation not found"):
        get_conversation("invalid-id")


def test_update_conversation(sample_df):
    conversation_id = create_conversation(sample_df)

    messages = [
        {"role": "user", "content": "Show total sales."}
    ]

    update_conversation(conversation_id, messages)

    conversation = get_conversation(conversation_id)

    assert conversation["messages"] == messages


def test_update_rejects_invalid_messages(sample_df):
    conversation_id = create_conversation(sample_df)

    with pytest.raises(ValueError, match="must be a list"):
        update_conversation(conversation_id, "invalid")


def test_delete_conversation(sample_df):
    conversation_id = create_conversation(sample_df)

    delete_conversation(conversation_id)

    assert conversation_id not in CONVERSATIONS


def test_delete_unknown_conversation():
    with pytest.raises(ValueError, match="Conversation not found"):
        delete_conversation("invalid-id")


def test_create_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty dataset"):
        create_conversation(pd.DataFrame())


def test_create_rejects_non_dataframe():
    with pytest.raises(ValueError, match="pandas DataFrame"):
        create_conversation([1, 2, 3])


def test_create_conversation_stores_owner_session_id(sample_df):
    owner_id = "session-owner-111111"
    conversation_id = create_conversation(sample_df, owner_session_id=owner_id)

    assert CONVERSATIONS[conversation_id]["owner_session_id"] == owner_id
    retrieved = get_conversation(conversation_id, owner_session_id=owner_id)
    assert retrieved["owner_session_id"] == owner_id


def test_create_rejects_blank_owner_session_id(sample_df):
    with pytest.raises(ValueError, match="owner_session_id"):
        create_conversation(sample_df, owner_session_id="   ")


def test_owner_can_update_and_delete_conversation(sample_df):
    owner_id = "session-owner-222222"
    conversation_id = create_conversation(sample_df, owner_session_id=owner_id)

    messages = [{"role": "user", "content": "Show summary."}]
    update_conversation(conversation_id, messages, owner_session_id=owner_id)
    assert get_conversation(conversation_id, owner_session_id=owner_id)["messages"] == messages

    delete_conversation(conversation_id, owner_session_id=owner_id)
    assert conversation_id not in CONVERSATIONS


def test_different_session_cannot_read_update_or_delete_conversation(sample_df):
    owner_id = "session-owner-aaaaaa"
    other_id = "session-other-bbbbbb"
    conversation_id = create_conversation(sample_df, owner_session_id=owner_id)
    original_messages = [{"role": "user", "content": "Original question"}]
    update_conversation(conversation_id, original_messages, owner_session_id=owner_id)

    with pytest.raises(ConversationOwnershipError) as read_exc:
        get_conversation(conversation_id, owner_session_id=other_id)
    assert owner_id not in str(read_exc.value)
    assert other_id not in str(read_exc.value)

    with pytest.raises(ConversationOwnershipError):
        get_conversation(conversation_id, owner_session_id=None)

    with pytest.raises(ConversationOwnershipError):
        update_conversation(
            conversation_id,
            [{"role": "user", "content": "Tampered"}],
            owner_session_id=other_id
        )
    assert get_conversation(conversation_id, owner_session_id=owner_id)["messages"] == original_messages

    with pytest.raises(ConversationOwnershipError):
        delete_conversation(conversation_id, owner_session_id=other_id)
    assert conversation_id in CONVERSATIONS


def test_session_cannot_claim_unowned_conversation(sample_df):
    conversation_id = create_conversation(sample_df)
    with pytest.raises(ConversationOwnershipError):
        get_conversation(conversation_id, owner_session_id="session-intruder-1234")
    with pytest.raises(ConversationOwnershipError):
        update_conversation(conversation_id, [], owner_session_id="session-intruder-1234")
    with pytest.raises(ConversationOwnershipError):
        delete_conversation(conversation_id, owner_session_id="session-intruder-1234")


def test_conversation_ttl_expiration_and_cleanup(sample_df):
    active_id = create_conversation(sample_df, owner_session_id="owner-act-1", ttl_seconds=60)
    expired_id = create_conversation(sample_df, owner_session_id="owner-exp-1", ttl_seconds=0)
    time.sleep(0.02)

    purged = cleanup_expired_conversations()
    assert purged == 1
    assert expired_id not in CONVERSATIONS
    assert active_id in CONVERSATIONS

    with pytest.raises(ValueError, match="Conversation not found"):
        get_conversation(expired_id, owner_session_id="owner-exp-1")


def test_conversation_activity_refreshes_on_access_and_update(sample_df):
    owner_id = "owner-refresh-1234"
    conv_id = create_conversation(sample_df, owner_session_id=owner_id, ttl_seconds=60)

    stale_ts = time.time() - 30
    CONVERSATIONS[conv_id]["last_active"] = stale_ts

    # Verified get refreshes last_active
    retrieved = get_conversation(conv_id, owner_session_id=owner_id)
    assert retrieved["last_active"] > stale_ts

    # Failed ownership check must NOT refresh last_active
    CONVERSATIONS[conv_id]["last_active"] = stale_ts
    with pytest.raises(ConversationOwnershipError):
        get_conversation(conv_id, owner_session_id="wrong-owner-9999")
    assert CONVERSATIONS[conv_id]["last_active"] == stale_ts

    # Verified update refreshes last_active
    update_conversation(conv_id, [{"role": "user", "content": "hi"}], owner_session_id=owner_id)
    assert CONVERSATIONS[conv_id]["last_active"] > stale_ts


def test_conversation_capacity_evicts_expired_first_and_never_evicts_active(sample_df, monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_CONVERSATIONS", "2")

    c1 = create_conversation(sample_df, owner_session_id="owner-a", ttl_seconds=0)
    c2 = create_conversation(sample_df, owner_session_id="owner-b", ttl_seconds=60)
    time.sleep(0.02)

    # Expired c1 is purged so c3 succeeds while c2 stays intact
    c3 = create_conversation(sample_df, owner_session_id="owner-c", ttl_seconds=60)
    assert c1 not in CONVERSATIONS
    assert c2 in CONVERSATIONS
    assert c3 in CONVERSATIONS

    # Capacity is now full with 2 active conversations; c4 must be rejected without evicting c2/c3
    with pytest.raises(ConversationCapacityError):
        create_conversation(sample_df, owner_session_id="owner-d", ttl_seconds=60)
    assert c2 in CONVERSATIONS
    assert c3 in CONVERSATIONS


def test_conversation_concurrent_creation_and_cleanup(sample_df, monkeypatch):
    monkeypatch.setenv("INSIGHTFORGE_MAX_CONVERSATIONS", "50")
    created_ids = []
    errors = []
    lock = threading.Lock()

    def worker(idx):
        try:
            cid = create_conversation(sample_df, owner_session_id=f"owner-{idx:04d}", ttl_seconds=60)
            cleanup_expired_conversations()
            with lock:
                created_ids.append(cid)
        except Exception as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(created_ids) == 20
    assert len(CONVERSATIONS) == 20
