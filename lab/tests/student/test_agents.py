from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config in `tmp_path` with a low compact threshold for tests."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=100,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, and protected against traversal."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("sv_a") == ""
    assert store.file_size("sv_a") == 0

    path = store.write_text("sv_a", "# Profile\n- location: Huế\n- note: Huế\n")
    assert path == store.path_for("sv_a")
    assert store.file_size("sv_a") == len(store.read_text("sv_a").encode("utf-8"))

    assert store.edit_text("sv_a", "Huế", "Đà Nẵng") is True
    assert store.read_text("sv_a") == "# Profile\n- location: Đà Nẵng\n- note: Huế\n"
    assert store.edit_text("sv_a", "không có trong file", "x") is False

    with pytest.raises(ValueError):
        store.path_for("../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and earlier facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Bảo Minh.")
    for i in range(10):
        manager.append("t1", "user", f"Đoạn hội thoại dài về kiến trúc hệ thống phần mềm số {i}. " * 6)

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert "bảo minh" in _norm(str(ctx["summary"]))

    manager.append("t2", "user", "Phiên độc lập")
    assert manager.compaction_count("t2") == 0
    assert len(manager.context("t2")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent remembers across restarts/threads while BaselineAgent forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    baseline.reply("sv_01", "session_1", "Mình tên là Bảo Trâm. Mình đang ở Huế.")
    advanced.reply("sv_01", "session_1", "Mình tên là Bảo Trâm. Mình đang ở Huế.")

    base_fresh = _norm(baseline.reply("sv_01", "session_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "bảo trâm" not in base_fresh and "huế" not in base_fresh

    restarted_adv = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(restarted_adv.reply("sv_01", "session_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "bảo trâm" in adv_fresh and "huế" in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of BaselineAgent vs AdvancedAgent on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(20):
        turn = f"Ghi chú dài về tối ưu prompt và compact memory trong agent lượt {idx}. " * 8
        baseline.reply("reader", "long_thread", turn)
        advanced.reply("reader", "long_thread", turn)

    assert advanced.compaction_count("long_thread") > 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify corrections overwrite old facts and noise/questions do not pollute User.md."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("sv_02", "t1", "Mình đang ở Cần Thơ. Mình làm data analyst.")
    agent.reply("sv_02", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.")
    agent.reply("sv_02", "t1", "Vinh chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("sv_02", "t1", "Team lead chỉ là câu đùa, nghề của mình vẫn là data analyst.")
    agent.reply("sv_02", "t2", "Mình có sống ở Cần Thơ không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("sv_02", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "quy nhơn" in ans and "data analyst" in ans
    assert "cần thơ" not in ans and "vinh" not in ans and "team lead" not in ans
