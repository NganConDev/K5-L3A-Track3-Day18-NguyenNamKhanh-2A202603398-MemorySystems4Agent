from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    format_profile_markdown,
    parse_profile_markdown,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_to_scoped: dict[str, str] = {}
        self.langchain_agent = None

    def _scoped_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_to_scoped[thread_id] = scoped
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped = self._thread_to_scoped.get(thread_id, thread_id)
        return self.compact_memory.compaction_count(scoped)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Extract stable profile facts from incoming message.
        updates = extract_profile_updates(message)

        # 2. Persist those facts into User.md if any updates were found.
        if updates:
            existing_text = self.profile_store.read_text(user_id)
            facts = parse_profile_markdown(existing_text)
            facts.update(updates)
            self.profile_store.write_text(user_id, format_profile_markdown(user_id, facts))

        # 3. Append user message into compact memory (scoped per user+thread).
        scoped_thread = self._scoped_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Estimate prompt-context load from User.md + summary + recent messages.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Generate response using persisted memory.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token counters.
        self.compact_memory.append(scoped_thread, "assistant", response_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        scoped = self._scoped_thread(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[attr-defined]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        _ = thread_id
        facts = parse_profile_markdown(self.profile_store.read_text(user_id))
        return answer_from_facts(
            message,
            facts,
            "Mình chưa có thông tin phù hợp trong hồ sơ người dùng.",
        )

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
