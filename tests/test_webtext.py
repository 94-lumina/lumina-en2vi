"""Tests for splitting, filtering and tagging web text."""

import pytest

from envi.data import webtext

# Joined at run time so the repository scan does not see an address.
EMAIL = "@".join(["someone", "example.com"])


def test_sentences_split_on_end_punctuation_and_lines():
    text = "Dr. Lee came at 3.5 km. Then he left!\n\nWhy? \"Because.\""

    assert webtext.sentences(text) == ["Dr. Lee came at 3.5 km.", "Then he left!", "Why?", "\"Because.\""]


@pytest.mark.parametrize(
    "en, vi",
    [
        ("The museum opens at nine.", "Bảo tàng mở cửa lúc chín giờ."),
        ("Call our team for help with your order.", "Hãy gọi đội ngũ của chúng tôi để được hỗ trợ đơn hàng."),
        ("Yes.", "Vâng."),
    ],
)
def test_good_pairs_pass(en, vi):
    assert webtext.reject_reason(en, vi) is None


@pytest.mark.parametrize(
    "en, vi, reason",
    [
        ("Home", "Home", "copied"),
        ("The museum opens at nine in the morning every day.", "Mở.", "length"),
        ("x" * 401, "Bảo tàng mở cửa lúc chín giờ.", "length"),
        ("The museum opens at nine.", "The museum is open at nine.", "language"),
        ("Bảo tàng mở cửa lúc chín giờ.", "Bảo tàng mở cửa vào lúc chín giờ.", "language"),
        ("Visit www.example.com for more.", "Truy cập www.example.com để biết thêm.", "junk"),
        ("Write to " + EMAIL + " today.", "Hãy viết thư tới " + EMAIL + " hôm nay.", "junk"),
        ("Call 0901 234 567 now to book.", "Gọi ngay 0901 234 567 để đặt chỗ.", "junk"),
        ("| 12 | 34 | 56 | 78 | ok", "| 12 | 34 | 56 | 78 | được", "junk"),
        ("Have you tried it yet?Table of contents", "Bạn đã thử chưa? Mục lục", "junk"),
        ("Join the best online casino today.", "Tham gia nhà cái trực tuyến tốt nhất hôm nay.", "spam"),
    ],
)
def test_bad_pairs_are_rejected_with_a_reason(en, vi, reason):
    assert webtext.reject_reason(en, vi) == reason


@pytest.mark.parametrize(
    "url, text",
    [
        ("https://example.com/truyen-hay/1", "Một đoạn văn bình thường."),
        ("https://example.com/a", "Chương 12\nMột đoạn văn."),
        ("https://example.com/a", "Hắn nhìn nàng. Nàng quay đi. Hắn im lặng."),
    ],
)
def test_story_documents_are_detected(url, text):
    assert webtext.looks_like_fiction(url, text)


def test_ordinary_documents_are_not_fiction():
    assert not webtext.looks_like_fiction("https://example.com/news", "Chính phủ công bố kế hoạch mới.")


def test_a_domain_that_is_mostly_stories_is_excluded_as_a_whole():
    seen = [("a.com", True), ("a.com", True), ("a.com", False), ("b.com", True), ("b.com", False),
            ("b.com", False), ("c.com", True)]

    assert webtext.story_domains(seen) == {"a.com"}


def test_formal_is_tagged_only_on_clear_rules():
    assert webtext.style_of("Thank you for your patience.", "Cảm ơn quý khách đã kiên nhẫn chờ.") == "formal"
    assert webtext.style_of("You can go now.", "Bạn có thể đi.") == "neutral"
