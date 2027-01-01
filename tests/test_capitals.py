import pytest

from envi.translate import soften_capitals


@pytest.mark.parametrize(
    "text, expected",
    [
        ("GET OUT OF HERE NOW!", "Get out of here now!"),
        ("[DOOR SLAMS]", "[Door slams]"),
        ("STOP!", "Stop!"),
        ("OK.", "OK."),
        ("I saw the FBI.", "I saw the FBI."),
        ("PRESS [1] TO JUMP", "Press [1] to jump"),
    ],
)
def test_only_a_line_written_all_in_capitals_is_lowered(text, expected):
    assert soften_capitals(text) == expected
