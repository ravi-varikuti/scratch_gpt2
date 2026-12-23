"""
Quality, structural, and deduplication filters for synthetic & curated robotics text.

Why this matters:
Synthetic data without verification degrades models ("model collapse" / repetition slop).
Every generated sample must pass:
  1. Length & printable-character sanity checks
  2. Degenerate repetition check (catches looping n-grams common in LLM generation)
  3. Structural check (for `<think>...</think>` reasoning mode)
  4. Exact SHA-256 deduplication + fast word 5-gram Jaccard near-deduplication
"""
from collections import Counter
import hashlib
import re


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def has_excessive_repetition(text: str, ngram_n: int = 6, max_repeat_ratio: float = 0.15) -> bool:
    """Reject text where too many word n-grams are exact duplicates (generation loops)."""
    words = text.lower().split()
    if len(words) < ngram_n * 3:
        return False
    ngrams = [tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)]
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return (1.0 - unique_ratio) > max_repeat_ratio


def check_reasoning_structure(text: str, min_think_chars: int = 80, min_answer_chars: int = 40) -> tuple[bool, str]:
    """Verify balanced `<think>...</think>` tags with substantive reasoning and answer."""
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False, "malformed_think_tags"
    m = _THINK_RE.search(text)
    if not m:
        return False, "unclosed_think_tag"
    think_body = m.group(1).strip()
    after_think = text[m.end() :].strip()
    if len(think_body) < min_think_chars:
        return False, "think_too_short"
    if len(after_think) < min_answer_chars:
        return False, "answer_too_short"
    return True, "ok"


class QualityFilter:
    """Stateful filter tracking exact hashes, near-duplicate shingles, and rejection stats."""

    def __init__(
        self,
        min_chars: int = 200,
        max_chars: int = 12_000,
        require_think_tags: bool = False,
        near_dup_threshold: float = 0.75,
        shingle_size: int = 5,
    ):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.require_think_tags = require_think_tags
        self.near_dup_threshold = near_dup_threshold
        self.shingle_size = shingle_size

        self.seen_hashes: set[str] = set()
        # Inverted index: first 4 min-hash-like sorted shingles -> list of shingle sets
        # Keeps near-dup check fast O(1) amortized for tens of thousands of synthetic docs.
        self._buckets: dict[str, list[frozenset[str]]] = {}
        self.stats: Counter = Counter()

    def _shingles(self, norm: str) -> frozenset[str]:
        words = norm.split()
        if len(words) < self.shingle_size:
            return frozenset([norm])
        return frozenset(
            " ".join(words[i : i + self.shingle_size])
            for i in range(len(words) - self.shingle_size + 1)
        )

    def _bucket_keys(self, shingles: frozenset[str]) -> list[str]:
        # Deterministic 4-signature LSH-style bands using md5 prefix of sorted shingles
        hashed = sorted(hashlib.md5(s.encode("utf-8")).hexdigest()[:12] for s in shingles)
        step = max(1, len(hashed) // 4)
        return [f"b{i}:{hashed[min(i * step, len(hashed) - 1)]}" for i in range(4)]

    def _is_near_duplicate(self, shingles: frozenset[str]) -> bool:
        keys = self._bucket_keys(shingles)
        candidates = []
        for k in keys:
            candidates.extend(self._buckets.get(k, ()))
        for cand in candidates:
            inter = len(shingles & cand)
            union = len(shingles | cand)
            if union > 0 and (inter / union) >= self.near_dup_threshold:
                return True
        for k in keys:
            self._buckets.setdefault(k, []).append(shingles)
        return False

    def check(self, text: str) -> tuple[bool, str]:
        self.stats["total"] += 1
        if not isinstance(text, str):
            self.stats["reject_non_string"] += 1
            return False, "non_string"

        cleaned = text.strip()
        if len(cleaned) < self.min_chars:
            self.stats["reject_too_short"] += 1
            return False, "too_short"
        if len(cleaned) > self.max_chars:
            self.stats["reject_too_long"] += 1
            return False, "too_long"

        # Reject garbled binary / excessive non-ASCII symbols
        non_ascii = sum(1 for c in cleaned if ord(c) > 127)
        if non_ascii / len(cleaned) > 0.15:
            self.stats["reject_non_ascii"] += 1
            return False, "non_ascii"

        if has_excessive_repetition(cleaned):
            self.stats["reject_repetition"] += 1
            return False, "repetition"

        if self.require_think_tags:
            ok, reason = check_reasoning_structure(cleaned)
            if not ok:
                self.stats[f"reject_{reason}"] += 1
                return False, reason

        norm = normalize_text(cleaned)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in self.seen_hashes:
            self.stats["reject_exact_dup"] += 1
            return False, "exact_dup"

        shingles = self._shingles(norm)
        if self._is_near_duplicate(shingles):
            self.stats["reject_near_dup"] += 1
            return False, "near_dup"

        self.seen_hashes.add(digest)
        self.stats["accepted"] += 1
        return True, "ok"

    def summary(self) -> str:
        total = max(1, self.stats["total"])
        acc = self.stats["accepted"]
        parts = [f"accepted={acc}/{total} ({100.0 * acc / total:.1f}%)"]
        for k, v in sorted(self.stats.items()):
            if k.startswith("reject_"):
                parts.append(f"{k}={v}")
        return " | ".join(parts)
