from __future__ import annotations

import re
from datetime import datetime

_DROP_TOPICS = frozenset(
    {
        "singing",
        "shorts",
        "Original_Song",
        "Music_Cover",
        "Teaser",
        "membersonly",
    }
)
_TALK_TOPICS = frozenset({"talk", "chatting", "morning"})
_TITLE_DROP = ("karaoke", "歌枠", "ゲスト", "guest")
_MIN_DURATION_S = 900
_OFFICIAL_GROUPS = frozenset({"Official", "Misc"})

#: Words a title uses to mark the language a stream is held in, by language.
_LANGUAGE_WORDS = {
    "en": ("en", "eng", "english", "英語"),
    "ja": ("jp", "jpn", "japanese", "日本語"),
    "id": ("id", "indo", "indonesian", "bahasa"),
}
#: A bracketed tag at most a few words long, e.g. 【EN】, [ENG], 【EN&JP】.
_TAG = re.compile(r"[【\[(（≪《〈]([^】\])）≫》〉]{1,24})[】\])）≫》〉]")
_TAG_SPLIT = re.compile(r"[\s&/・,+|＆／]+")
_ONLY = re.compile(r"(english|japanese|英語|日本語)\s*(only|のみ)", re.IGNORECASE)


def title_languages(title: str) -> set[str]:
    """The languages a title marks its stream as held in: ``{"en"}`` for
    【EN】, ``{"en", "ja"}`` for 【EN&JP】, empty when it marks none. Only a
    bracketed tag made entirely of language words counts (with a trailing
    配信/only), or an "English only" phrase, so a game title that merely
    contains such a word does not."""
    found: set[str] = set()
    for tag in _TAG.findall(title):
        words = [w for w in _TAG_SPLIT.split(tag.lower()) if w]
        words = [w.removesuffix("配信") for w in words if w not in ("only", "のみ", "stream")]
        langs = [
            lang for word in words for lang, names in _LANGUAGE_WORDS.items() if word in names
        ]
        if words and len(langs) == len(words):
            found.update(langs)
    for match in _ONLY.finditer(title):
        word = match.group(1).lower()
        found.update(lang for lang, names in _LANGUAGE_WORDS.items() if word in names)
    return found


def speaks(video: dict, language: str, *, marked_only: bool = False) -> bool:
    """Whether a stream is held in ``language``, by its title. A stream
    marked in another language, or in several, is not. An unmarked stream
    counts only for a talent's own language (``marked_only=False``)."""
    marked = title_languages(video.get("title") or "")
    if marked:
        return marked == {language}
    return not marked_only


def filter_videos(videos: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for video in videos:
        if video.get("type") != "stream":
            continue
        if video.get("status") in {"missing", "upcoming"}:
            continue
        if video.get("topic_id") == "singing":
            continue
        mentions = video.get("mentions")
        if mentions:
            continue
        kept.append(video)
    return kept


def is_hololive_talent(channel: dict) -> bool:
    if channel.get("type") != "vtuber" or channel.get("inactive"):
        return False
    group = channel.get("suborg") or channel.get("group") or ""
    if group in _OFFICIAL_GROUPS:
        return False
    if "HOLOSTARS" in group.upper():
        return False
    return True


def reject_reason(video: dict) -> str | None:
    if video.get("type") != "stream":
        return "not_stream"
    topic = video.get("topic_id")
    if topic in _DROP_TOPICS:
        return f"topic:{topic}"
    if video.get("mentions"):
        return "collab"
    duration = video.get("duration") or 0
    if duration < _MIN_DURATION_S:
        return "too_short"
    title = video.get("title") or ""
    lowered = title.lower()
    for needle in _TITLE_DROP:
        if needle in lowered or needle in title:
            if needle in ("ゲスト", "guest"):
                return "title_guest"
            return "title_singing"
    return None


def score_video(video: dict) -> float | None:
    if reject_reason(video) is not None:
        return None
    topic = video.get("topic_id")
    if topic in _TALK_TOPICS:
        score = 40.0
    elif topic == "watchalong":
        score = 0.0
    elif topic is None:
        score = 20.0
    else:
        score = 10.0
    minutes = (video.get("duration") or 0) / 60.0
    if 30 <= minutes <= 180:
        score += 30.0
    elif minutes > 180:
        score += 20.0
    else:
        score += 10.0
    return score


def reliability_band(video: dict) -> str | None:
    if reject_reason(video) is not None:
        return None
    topic = video.get("topic_id")
    minutes = (video.get("duration") or 0) / 60.0
    talk = topic in _TALK_TOPICS
    if topic == "watchalong":
        return "low"
    if talk and 30 <= minutes <= 180:
        return "high"
    if minutes < 30:
        return "low"
    return "mid"


def _available_dt(video: dict) -> datetime | None:
    raw = video.get("available_at") or video.get("published_at")
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw
    text = str(raw).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _eligible_by_month(videos: list[dict]) -> dict[str, list[tuple[float, float, dict]]]:
    """Bucket eligible videos per calendar month ("YYYY-MM" of
    available_at, same key as pick_monthly has always used), each entry
    carrying (score, available_at timestamp, row)."""
    by_month: dict[str, list[tuple[float, float, dict]]] = {}
    for video in videos:
        points = score_video(video)
        when = _available_dt(video)
        if points is None or when is None:
            continue
        key = f"{when.year:04d}-{when.month:02d}"
        by_month.setdefault(key, []).append((points, when.timestamp(), video))
    return by_month


def pick_monthly(videos: list[dict]) -> list[dict]:
    return pick_monthly_n(videos, n=1)


def pick_monthly_n(videos: list[dict], n: int = 1) -> list[dict]:
    """Per calendar month, the n highest-scored eligible streams
    (STATE R3: multi-clip months). Ties on score break by newest
    available_at first (same (-score, -timestamp) sort as pick_monthly
    and pick_for_year). Within a month the output order is
    (score desc, available_at desc); months are ascending. A month with
    fewer eligible streams than n contributes all of them; a month with
    zero eligible streams is absent. n applies per month, not globally;
    n=1 reproduces pick_monthly exactly (pick_monthly delegates here)."""
    by_month = _eligible_by_month(videos)
    take = max(n, 0)
    picked: list[dict] = []
    for key in sorted(by_month):
        bucket = sorted(by_month[key], key=lambda item: (-item[0], -item[1]))
        picked.extend(video for _, _, video in bucket[:take])
    return picked


def pick_for_year(videos: list[dict], year: int, n: int = 4) -> list[dict]:
    scored: list[tuple[float, dict, datetime]] = []
    for video in videos:
        points = score_video(video)
        when = _available_dt(video)
        if points is None or when is None or when.year != year:
            continue
        scored.append((points, video, when))
    by_quarter: dict[int, list[tuple[float, dict, datetime]]] = {1: [], 2: [], 3: [], 4: []}
    for item in scored:
        by_quarter[(item[2].month - 1) // 3 + 1].append(item)
    picked: list[dict] = []
    used: set[str] = set()
    for q in (1, 2, 3, 4):
        bucket = sorted(by_quarter[q], key=lambda it: (-it[0], -it[2].timestamp()))
        if not bucket:
            continue
        video = bucket[0][1]
        picked.append(video)
        used.add(video["id"])
        if len(picked) == n:
            return picked
    rest = sorted(scored, key=lambda it: (-it[0], -it[2].timestamp()))
    for points, video, when in rest:
        if video["id"] in used:
            continue
        picked.append(video)
        used.add(video["id"])
        if len(picked) == n:
            break
    return picked
