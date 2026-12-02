from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_USER_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_QUESTION_END_RE = re.compile(r"\?\s*$")
_META_REQUEST_RE = re.compile(
    r"^(?:bạn\s+(?:có\s+thể|thử\s+nhớ|có\s+biết)|nhắc\s+lại|sang\s+thread\s+mới)",
    re.IGNORECASE,
)

_NEGATED_LOC_RE = re.compile(
    r"(?:không\s+còn\s+ở|không\s+sống\s+ở|không\s+phải\s+nơi\s+ở|chỉ\s+là\s+nơi|đi\s+họp|ra\s+họp|trước\s+đó\s+có\s+nhắc)",
    re.IGNORECASE,
)
_POSITIVE_LOC_RE = re.compile(
    r"(?:hiện\s+(?:đang\s+)?ở|đang\s+sống\s+ở|chuyển\s+sang(?:\s+sống)?\s+ở|nơi\s+ở\s+hiện\s+tại(?:\s+là)?|đang\s+làm\s+việc\s+ở|\bở)\s+",
    re.IGNORECASE,
)

_JOKE_CLAUSE_RE = re.compile(
    r"(?:chỉ\s+là\s+câu\s+đùa|đùa\s+với\s+đồng\s+nghiệp|nói\s+đùa|không\s+còn\s+làm|đừng\s+nói|thông\s+tin\s+cũ)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = user_id.strip()
        if ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        slug = _UNSAFE_USER_CHARS.sub("_", raw).strip("_") or "user"
        if slug != raw:
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"
        else:
            folder = slug

        root_resolved = self.root_dir.resolve()
        target = (root_resolved / folder / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def _is_question_or_meta(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if _QUESTION_END_RE.search(s):
        return True
    if _META_REQUEST_RE.search(s):
        return True
    return False


def _extract_name(sentence: str) -> str | None:
    patterns = (
        r"(?:mình\s+tên\s+(?:là\s+)?|tên\s+mình\s+(?:là\s+)?|tên\s+là\s+)([^\.,;!?]+)",
        r"(?:^|[,;:])\s*tên\s+([A-ZÀ-ỸĐ][^\.,;!?]{1,40})",
    )
    for pat in patterns:
        m = re.search(pat, sentence, re.IGNORECASE if "mình" in pat or "là" in pat else 0)
        if m:
            candidate = normalize_text(m.group(1))
            # Avoid matching interrogatives or trailing clauses
            candidate = re.split(r"\s+(?:và|còn|hiện|đang|nghề)\b", candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if candidate and not re.match(r"^(?:gì|nào|đâu|ai)\b", candidate, re.IGNORECASE):
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    locs = find_known_locations(sentence)
    if not locs:
        return None

    clauses = re.split(r"\s*(?:,|;|\bnhưng\b|\bchứ\b|\bcòn\b|\btuy nhiên\b)\s*", sentence, flags=re.IGNORECASE)
    selected: str | None = None
    for clause in clauses:
        clause_locs = find_known_locations(clause)
        if not clause_locs:
            continue
        if _NEGATED_LOC_RE.search(clause):
            continue
        if _POSITIVE_LOC_RE.search(clause):
            # If clause says "từ X sang Y", take the last location (destination).
            selected = clause_locs[-1][0]
    return selected


def _extract_profession(sentence: str) -> str | None:
    if re.match(r"^\s*nếu\b", sentence, re.IGNORECASE):
        return None
    clauses = re.split(r"\s*(?:,|;|\bnhưng\b|\bchứ\b)\s*", sentence, flags=re.IGNORECASE)
    for clause in clauses:
        if _JOKE_CLAUSE_RE.search(clause):
            continue
        m = re.search(
            r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là|"
            r"đang\s+làm|giờ\s+chuyển\s+sang(?:\s+làm)?|chuyển\s+sang(?:\s+làm)?|nghề)\s+([^\.,;!?]+)",
            clause,
            re.IGNORECASE,
        )
        if not m:
            continue
        raw = normalize_text(m.group(1))
        if raw.casefold().startswith(("việc ", "quen ", "bài ", "gì", "sống ")):
            continue
        cleaned = re.split(r"\s+(?:cho|từ\s+xa|ở|tại|nữa)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if cleaned and not _JOKE_CLAUSE_RE.search(cleaned):
            return cleaned
    return None


def _extract_response_style(sentence: str) -> str | None:
    low = sentence.casefold()
    has_style_topic = any(k in low for k in ("trả lời", "giải thích", "style", "bullet", "câu trả lời"))
    has_preference = any(k in low for k in ("muốn", "thích", "hãy", "ưu tiên", "nhấn", "gọn", "bullet"))
    if has_style_topic and has_preference:
        return normalize_text(sentence).rstrip(".")
    return None


def _extract_interests(sentence: str) -> str | None:
    m = re.search(
        r"(?:mình\s+(?:rất\s+)?thích|quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|đang\s+(?:học\s+thêm|ôn\s+lại)\s+(?:về\s+)?)"
        r"([^\.,;!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if not m:
        return None
    candidate = normalize_text(m.group(1))
    low = candidate.casefold()
    if any(k in low for k in ("trả lời", "câu trả lời", "cách giải thích", "kiểu")):
        return None
    if re.search(r"\b(?:python|ai|mlops|rag|agent|benchmark|evaluation|memory)\b", low):
        return candidate
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    m = re.search(r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\.,;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    m2 = re.search(r"vẫn\s+uống\s+([^\.,;!?]+?)(?:\s+như\s+cũ)?$", sentence, re.IGNORECASE)
    if m2:
        return normalize_text(m2.group(1))
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    m = re.search(r"món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+([^\.,;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    return None


def _extract_pet(sentence: str) -> str | None:
    m = re.search(r"(?:nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?|nhớ\s+con\s+)([^\.,;!?]*corgi[^\.,;!?]*|[^\.,;!?]*mèo[^\.,;!?]*|[^\.,;!?]*chó[^\.,;!?]*)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1))
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from raw user text while ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question_or_meta(sentence):
            continue

        if name := _extract_name(sentence):
            updates["name"] = name
        if location := _extract_location(sentence):
            updates["location"] = location
        if profession := _extract_profession(sentence):
            updates["profession"] = profession
        if style := _extract_response_style(sentence):
            updates["response_style"] = style
        if interests := _extract_interests(sentence):
            updates["interests"] = interests
        if drink := _extract_favorite_drink(sentence):
            updates["favorite_drink"] = drink
        if food := _extract_favorite_food(sentence):
            updates["favorite_food"] = food
        if pet := _extract_pet(sentence):
            updates["pet"] = pet

    return updates


def _format_summary_item(role: str, content: str) -> str:
    clean = normalize_text(content)
    if not clean:
        return ""
    if role == "user":
        facts = extract_profile_updates(clean)
        if facts:
            fact_str = "; ".join(f"{k}: {v}" for k, v in facts.items())
            return f"[fact] {fact_str}"
    first_sentence = split_sentences(clean)[0] if split_sentences(clean) else clean
    snippet = first_sentence[:120].rstrip()
    if len(first_sentence) > 120:
        snippet += "..."
    prefix = "U" if role == "user" else "A"
    return f"{prefix}: {snippet}"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, prioritizing stable facts."""

    if not messages or max_items <= 0:
        return ""

    fact_items: list[str] = []
    other_items: list[str] = []
    seen: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        item = _format_summary_item(role, content)
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        if item.startswith("[fact]"):
            fact_items.append(item)
        else:
            other_items.append(item)

    if len(fact_items) >= max_items:
        selected = fact_items[-max_items:]
    else:
        remaining = max_items - len(fact_items)
        selected = fact_items + other_items[-remaining:]
    return "\n".join(selected)


def _merge_summaries(existing: str, incoming: str, max_items: int = 8) -> str:
    lines = [line.strip() for line in (existing.splitlines() + incoming.splitlines()) if line.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for line in lines:
        key = line.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(line)

    fact_lines = [line for line in deduped if line.startswith("[fact]")]
    other_lines = [line for line in deduped if not line.startswith("[fact]")]
    if len(fact_lines) >= max_items:
        merged = fact_lines[-max_items:]
    else:
        merged = fact_lines + other_lines[-(max_items - len(fact_lines)) :]
    return "\n".join(merged)


def parse_profile_markdown(content: str) -> dict[str, str]:
    """Parse structured `- **key**: value` lines from `User.md`."""

    facts: dict[str, str] = {}
    for line in (content or "").splitlines():
        m = re.match(r"^\s*-\s*\*\*([^*]+)\*\*\s*:\s*(.+?)\s*$", line)
        if m:
            facts[m.group(1).strip()] = m.group(2).strip()
    return facts


def format_profile_markdown(user_id: str, facts: dict[str, str]) -> str:
    """Render profile facts into deterministic `User.md` markdown."""

    lines = [f"# User Profile: {user_id}", ""]
    for key, value in facts.items():
        lines.append(f"- **{key}**: {value}")
    return "\n".join(lines) + "\n"


def answer_from_facts(question: str, facts: dict[str, str], empty_message: str) -> str:
    """Generate a deterministic response to a recall/profile question from a facts dict."""

    q = normalize_text(question).casefold()
    is_question = "?" in question or any(
        kw in q
        for kw in (
            "tên",
            "ở đâu",
            "nơi ở",
            "nơi mình",
            "còn ở",
            "sống ở",
            "nghề",
            "style",
            "kiểu trả lời",
            "quan tâm",
            "đồ uống",
            "món ăn",
            "nuôi",
            "con gì",
            "nhắc lại",
            "tóm tắt",
            "là ai",
        )
    )
    if not is_question:
        return "Đã ghi nhận thông tin bạn chia sẻ."

    if not facts:
        return empty_message

    wanted: list[str] = []
    if "tên" in q or "là ai" in q:
        wanted.append("name")
    if any(k in q for k in ("ở đâu", "nơi ở", "nơi mình", "còn ở", "sống ở")):
        wanted.append("location")
    if "nghề" in q or "làm gì" in q:
        wanted.append("profession")
    if any(k in q for k in ("style", "kiểu trả lời", "trả lời")):
        wanted.append("response_style")
    if "quan tâm" in q:
        wanted.append("interests")
    if "đồ uống" in q:
        wanted.append("favorite_drink")
    if "món ăn" in q:
        wanted.append("favorite_food")
    if any(k in q for k in ("nuôi", "thú cưng", "con gì")):
        wanted.append("pet")

    if not wanted and any(k in q for k in ("nhắc lại", "tóm tắt")):
        wanted = list(facts.keys())

    parts: list[str] = []
    for key in wanted:
        if key in facts and facts[key]:
            label = PROFILE_FIELDS.get(key, key)
            parts.append(f"{label}: {facts[key]}")

    if not parts:
        return empty_message
    return "; ".join(parts) + "."


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages and summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, summary: str, messages: list[dict[str, str]]) -> int:
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        if self._context_tokens(summary, messages) > self.threshold_tokens:
            keep = max(0, self.keep_messages)
            cutoff = len(messages) - keep if keep > 0 else len(messages)
            if cutoff > 0:
                older = messages[:cutoff]
                recent = messages[cutoff:]
                older_summary = summarize_messages(older)
                thread["summary"] = _merge_summaries(summary, older_summary)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
