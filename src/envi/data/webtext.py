"""Splitting, filtering and tagging of web text. Rules only, no model."""

import re
from collections import Counter
from urllib.parse import unquote, urlsplit

# A sentence ends at . ! ? or an ellipsis, followed by space and something that can start one.
_END = re.compile(r"(?<=[.!?…])(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMrs\.)(?<!\bTP\.)\s+(?=[\"'“‘(\[]?[A-ZÀ-Ỹ0-9Đ])")

MAX_CHARS = 400
# Vietnamese writes one syllable per word, so it usually has more words than English.
RATIO = (0.5, 3.0)
_VIETNAMESE = re.compile(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]", re.I)
_JUNK = re.compile(r"https?://|www\.|\S+@\S+\.\w+|(?:\d[ .\-]?){9,}|©|\|.*\||[<>{}]"
    # Two sentences glued together, as left behind by stripped page layout.
    r"|[a-zà-ỹ][.?!][A-ZÀ-Ỹ][a-zà-ỹ]")
_SPAM = re.compile(
    r"(?<!\w)(?:casino|porn\w*|viagra|sex|nhà cái|cá cược|cá độ|khiêu dâm|gái gọi|lô đề)(?!\w)", re.I
)

_STORY_URL = re.compile(
    r"truyen|ngontinh|ngon-tinh|tienhiep|tien-hiep|kiemhiep|kiem-hiep|dammy|dam-my|convert|wattpad|webnovel|"
    r"metruyen|sstruyen|tangthuvien|wikidich|novel|chuong-\d",
    re.I,
)
_HEADING = re.compile(r"^\s*(?:Chương|CHƯƠNG|Hồi thứ)\s+\d+", re.M)
_STRONG = re.compile(r"(?<!\w)(?:hắn|nàng|ngươi)(?!\w)", re.I)
_PRONOUN = re.compile(r"(?<!\w)(?:mày|tao|cậu|anh|em|ta|cô ấy|y)(?!\w)", re.I)
_QUOTE = re.compile(r"^\s*[\"“”\-–—]", re.M)

_EN_YOU = re.compile(r"(?<!\w)(?:you|your|yours)(?!\w)", re.I)
_FORMAL = re.compile(r"(?<!\w)(?:quý vị|quý khách|thưa ông|thưa bà|thưa ngài)(?!\w)", re.I)


def sentences(text: str) -> list[str]:
    return [part.strip() for line in text.split("\n") for part in _END.split(line) if part.strip()]


def reject_reason(en: str, vi: str) -> str | None:
    """Why a pair must not be used, or None if it passes."""
    if en.casefold() == vi.casefold():
        return "copied"
    en_words, vi_words = len(en.split()), len(vi.split())
    if max(len(en), len(vi)) > MAX_CHARS or not en_words or not vi_words:
        return "length"
    # Very short lines vary too much for a ratio to mean anything.
    if max(en_words, vi_words) > 4 and not RATIO[0] <= vi_words / en_words <= RATIO[1]:
        return "length"
    letters = sum(char.isalpha() for char in en + vi)
    if _JUNK.search(en) or _JUNK.search(vi) or letters < 0.6 * len((en + vi).replace(" ", "")):
        return "junk"
    if _SPAM.search(en) or _SPAM.search(vi):
        return "spam"
    # Names with Vietnamese letters are fine in English; a whole Vietnamese sentence is not.
    marked = len(_VIETNAMESE.findall(en))
    if marked > 0.08 * len(en) or (vi_words > 3 and not _VIETNAMESE.search(vi)):
        return "language"
    return None


def looks_like_fiction(url: str, text: str) -> bool:
    if _STORY_URL.search(unquote(url)) or _HEADING.search(text) or len(_STRONG.findall(text)) >= 3:
        return True
    return len(_QUOTE.findall(text)) >= 5 and len(_PRONOUN.findall(text)) >= 8


def domain(url: str) -> str:
    return urlsplit(url).netloc.lower()


def story_domains(seen: list[tuple[str, bool]]) -> set[str]:
    """Domains where at least two documents, and at least half, look like fiction."""
    total, flagged = Counter(), Counter()
    for name, fiction in seen:
        total[name] += 1
        flagged[name] += fiction
    return {name for name, count in total.items() if flagged[name] >= 2 and flagged[name] / count >= 0.5}


def style_of(en: str, vi: str) -> str:
    return "formal" if _EN_YOU.search(en) and _FORMAL.search(vi) else "neutral"
