from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality heuristic in [0, 5]:

    `4.0 * recall_points(answer, expected) + length_bonus`,
    where `length_bonus` is 1.0 for concise non-empty replies (10..500 chars),
    0.5 for very short/long non-empty replies, and 0.0 for empty replies.
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0
    recall_part = 4.0 * recall_points(stripped, expected)
    length_bonus = 1.0 if 10 <= len(stripped) <= 500 else 0.5
    return round(min(5.0, max(0.0, recall_part + length_bonus)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over many conversations using fresh recall threads."""

    _ = config
    unique_users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_mem_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)

    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = conv["id"]
        user_id = conv["user_id"]
        train_thread = f"{conv_id}::train"
        thread_ids.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{idx}"
            thread_ids.append(recall_thread)
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = str(result.get("response", ""))
            expected = list(rq.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in thread_ids)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in thread_ids)
    compactions = sum(agent.compaction_count(tid) for tid in thread_ids)
    final_mem_bytes = sum(agent.memory_file_size(uid) for uid in unique_users)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 4),
        memory_growth_bytes=final_mem_bytes - initial_mem_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-style markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        state_dir = Path(tmp_dir) / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        suite_config = replace(base_config, state_dir=state_dir)

        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
        print(f"## {title}")
        print(format_rows(rows))
        print()


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    _run_suite("Standard Benchmark (10 conversations, 101 turns, 14 recall questions)", standard, config)
    _run_suite("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)", stress, config)


if __name__ == "__main__":
    main()
