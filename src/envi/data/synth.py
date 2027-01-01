"""Synthetic dialogue: a model writes an English scene, then translates it.

Everything that should vary between scenes (relationship, length, ending) and the forms of
address are chosen by code: each call sees one scene, and wrong lines can then be detected.
"""

import json
import random
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from envi.markup import protected_tokens

# chat(messages, sample) -> reply text
Chat = Callable[[list[dict[str, str]], bool], str]

NAMES = {
    "male": [
        "Arlen", "Marcus", "Theo", "Kaito", "Rowan", "Elias", "Victor", "Dario", "Nolan", "Silas", "Adrian",
        "Bram", "Cyrus", "Dorian", "Felix", "Gideon", "Hugo", "Ivan", "Jonah", "Lucas", "Mateo", "Owen",
        "Rafael", "Soren", "Tobias",
    ],
    "female": [
        "Mira", "Selene", "Nora", "Iris", "Kiera", "Lena", "Vesna", "Talia", "June", "Wren", "Ada", "Bianca",
        "Clara", "Dana", "Elena", "Freya", "Greta", "Hana", "Ingrid", "Juno", "Lyra", "Maren", "Nadia",
        "Petra", "Sabine",
    ],
}
MOODS = ["tense", "playful", "sad", "urgent", "calm", "angry", "hopeful", "suspicious", "awkward", "warm"]
EXTRAS = [None, None, None, None, None, "one line that is cut off with ... or -"]
GAME_TERMS = "one or two invented game terms"
ENDINGS = [
    "a promise or an oath",
    "a farewell",
    "a sharp refusal",
    "a quiet warning",
    "a question left unanswered",
    "a small decision",
    "a short, plain remark",
]

SIMILAR_AGE = "They are adults of similar age, not related to each other."
# Ranked pairs for epic scenes: (role, self form, form for the listener) for each side.
EPIC_PEERS = ["knight", "warden", "wanderer", "sorcerer", "oracle", "mercenary", "exiled heir", "blacksmith"]
EPIC_RANKS = [
    (("monarch", "ta", "ngươi"), ("sworn knight or advisor", "thần", "bệ hạ")),
    (("commander", "ta", "ngươi"), ("soldier under their command", "thuộc hạ", "ngài")),
    (("master", "ta", "con"), ("apprentice", "con", "sư phụ")),
    (("ancient spirit", "ta", "ngươi"), ("respectful traveler", "tôi", "ngài")),
]

# genre, settings, roles
WORLDS = {
    "neutral": (
        "science fiction game",
        ["a repair bay on a space station", "a research outpost in a desert", "a train crossing a frozen plain",
         "a control room during a storm", "a training simulator", "a quiet museum at closing time",
         "a hydroponics deck", "a cargo dock", "an underwater laboratory", "a weather station on a mountain",
         "a medical bay", "a server room", "a rover on a red plain", "an orbital elevator",
         "an archive terminal", "a checkpoint at a dome city", "a shuttle cockpit", "a mining tunnel"],
        ["engineer", "new recruit", "guide", "pilot", "researcher", "visitor"],
    ),
    "casual": (
        "coming-of-age story",
        ["a school rooftop", "a late-night online game", "a bus stop in the rain", "a garage band rehearsal",
         "a cheap noodle shop", "a camping trip", "a library study room", "a skate park", "a convenience store",
         "a dorm room", "a football pitch after practice", "a karaoke booth", "a part-time job break",
         "a cinema queue", "a bike ride home", "a school festival stall", "a rented beach house",
         "a group video call"],
        ["classmate", "best friend", "teammate", "neighbor"],
    ),
    "formal": (
        "drama film",
        ["a courtroom", "a job interview", "a hospital consultation room", "a board meeting",
         "a bank office", "a press conference", "a police station front desk", "a university office",
         "a hotel reception", "an insurance claim desk", "a parliamentary hearing", "a gallery auction",
         "an airport immigration desk", "a school principal's office", "a law firm", "a city council chamber",
         "a shareholders' dinner", "an embassy waiting room"],
        ["lawyer", "witness", "doctor", "patient's relative", "manager", "applicant", "official", "reporter"],
    ),
    "rough": (
        "crime film",
        ["a back alley", "an abandoned warehouse", "a pool hall after closing", "a prison yard",
         "a getaway car", "the dock at night", "a junkyard", "a motel room", "a parking garage",
         "a butcher's back room", "a boxing gym", "a rooftop at night", "a card game in a basement",
         "a gas station", "a stalled van on a highway", "a pawn shop", "a construction site",
         "a fishing boat"],
        ["debt collector", "gambler", "driver", "gang member", "old rival", "lookout"],
    ),
    "epic": (
        "dark fantasy game",
        ["the gate of a ruined fortress", "a shrine in a dead forest", "a throne hall at dawn",
         "a camp before a siege", "a forge inside a mountain", "a ferry over a black lake",
         "a library of sealed scrolls", "a battlefield at dusk", "a watchtower in the snow",
         "a crypt under a chapel", "a bridge over a chasm", "a burned village", "a harbor of broken ships",
         "a council tent", "a mountain pass", "an orchard that never fruits", "a dragon's empty lair",
         "a market in a walled city"],
        EPIC_PEERS,
    ),
    "couple": (
        "romance film",
        ["a small kitchen at night", "a train platform", "a hospital corridor", "a balcony after a party",
         "a car stuck in traffic", "a half-packed apartment", "a beach out of season", "a supermarket aisle",
         "a bedroom before sunrise", "a wedding reception", "a laundromat", "a ferry deck",
         "a restaurant at closing", "a rainy doorway", "an airport departure gate", "a garden at dusk",
         "a mountain cabin", "a taxi ride home"],
        ["boyfriend:girlfriend", "husband:wife"],
    ),
}
SITUATIONS = {
    "neutral": [
        "something has just broken", "one of them is learning a task", "a reading makes no sense",
        "they must choose a route", "a delivery is missing", "a system asks for confirmation",
        "a small mistake has to be reported", "time is running short", "one finds an old recording",
        "they disagree about a rule", "a door will not open", "a shift is ending", "an alarm may be false",
        "one asks about the other's past work", "supplies have to be counted", "a test has to be repeated",
    ],
    "casual": [
        "one forgot a promise", "exam results are out", "planning the weekend", "one is moving away",
        "a secret slips out", "arguing about a film", "one needs to borrow money", "a crush is mentioned",
        "somebody is late again", "sharing bad news", "teasing about a haircut", "a lost phone",
        "deciding what to eat", "a band or team is falling apart", "one is nervous before a performance",
        "making up after a quarrel",
    ],
    "formal": [
        "a request is refused", "a document is missing", "a fee is disputed", "a statement is checked",
        "bad news has to be delivered", "a deadline must be extended", "an offer is negotiated",
        "a complaint is filed", "an identity is verified", "a decision is appealed", "a mistake is admitted",
        "a contract is about to be signed", "a question is evaded", "a favor is asked carefully",
        "a schedule is changed", "a concern about safety is raised",
    ],
    "rough": [
        "money is owed", "a job has gone wrong", "one suspects a betrayal", "splitting the take",
        "police may be close", "a package is missing", "one wants out", "a lie is caught",
        "a warning is delivered", "old scores come up", "a bet is lost", "someone talked too much",
        "a plan is argued over", "one is hurt and hiding it", "a stranger has been asking questions",
        "a favor is called in",
    ],
    "epic": [
        "an oath is being tested", "a relic has been taken", "a messenger brings grave news",
        "one asks for passage", "a betrayal comes to light", "a last defence is planned",
        "a curse is beginning to work", "a bargain is offered", "one confesses a failure",
        "a prisoner's fate is decided", "a prophecy is doubted", "a weapon must be forged or destroyed",
        "they part before battle", "an old debt is claimed", "a guardian bars the way",
        "a king's command is questioned",
    ],
    "couple": [
        "one is about to leave", "an anniversary was forgotten", "a message is found",
        "planning where to live", "one had a bad day at work", "money worries", "a jealous moment",
        "cooking goes wrong", "one is sick", "a proposal is hinted at", "making up after a fight",
        "meeting the family tomorrow", "one cannot sleep", "good news is shared", "a promise is broken",
        "remembering how they met",
    ],
}
STYLE_GROUPS = tuple(WORLDS)

STYLE_NOTES = {
    "neutral": "Plain modern speech with few particles; drop pronouns where Vietnamese naturally does.",
    "casual": "Sound like close friends talking.",
    "formal": "Polite spoken Vietnamese, not memo language; put ạ in only a few lines. "
    "Express politeness the Vietnamese way, not by translating \"please\" word for word.",
    "rough": "Rough speech is welcome (đếch, xạo), but no very crude profanity.",
    "epic": "Slightly archaic, not heavy: use liệu... chăng where natural, avoid ornate Sino-Vietnamese idioms. "
    "Never use ạ, nhé, nhỉ, hả or modern, office or legal words (hợp đồng, miễn phí, trách nhiệm). "
    'Inclusive "we" is "chúng ta", never a bare "ta". Vary commands with đừng; use chớ sparingly.',
    "couple": "Sound like a couple in a film; no pet names unless the English has them.",
}
# Tone references written by Gemma 4 31B (Apache-2.0). Never add lines from testsets/.
STYLE_EXAMPLES = {
    "neutral": [
        ("The label looked identical through the visor.", "Nhìn qua kính che mặt, nhãn dán trông giống hệt nhau."),
        ("Let's call it a sensor test and restart from section two.",
         "Cứ coi như đây là bài kiểm tra cảm biến và bắt đầu lại từ phần hai."),
    ],
    "casual": [
        ("I carried us through the whole swamp level.", "Mình gánh cả hai qua nguyên màn đầm lầy còn gì."),
        ("One more match, or are you crashing?", "Làm thêm trận nữa hay cậu đi ngủ đây?"),
        ("Blackmail at two in the morning. Classic Talia.", "Hai giờ sáng còn tống tiền. Đúng chuẩn Talia luôn."),
    ],
    "formal": [
        ("They wouldn't release my mother's medical trust without it.",
         "Không có chữ ký đó, họ không giải ngân quỹ chữa bệnh của mẹ tôi."),
        ("Please sit down before we sign the remaining pages.",
         "Mời ông ngồi xuống đã, rồi chúng ta ký nốt mấy trang còn lại."),
    ],
    "rough": [
        ("Last time I drove you, I ate six months inside.", "Lần trước tao chở mày, tao phải bóc lịch sáu tháng."),
        ("Walk past that dumpster and don't come back before sunrise.",
         "Đi qua cái thùng rác kia đi, đừng có vác mặt về trước lúc trời sáng."),
        ("You're bluffing. You dumped them to save your own neck.",
         "Mày xạo vừa thôi. Mày bỏ mặc bọn nó để giữ cái mạng mình chứ gì."),
    ],
    "epic": [
        ("Do not look down when your boots hit the mud.", "Khi bước chân ngươi chạm bùn, chớ có nhìn xuống."),
        ("Had I spoken, you would have marched twice as many.", "Nếu ta lên tiếng, ngươi hẳn đã điều quân gấp đôi."),
        ("Once the dusk fades, nothing here belongs to the living.",
         "Một khi hoàng hôn tắt hẳn, chẳng còn thứ gì ở đây thuộc về người sống."),
    ],
    "couple": [
        ("We've moved three feet since that song ended.",
         "Từ lúc hết bài hát kia đến giờ, mình mới nhích được chưa đầy một mét."),
        ("Split it with me? No, never mind, you take it.", "Chia đôi với em nhé? Thôi khỏi, anh ăn đi."),
        ("Your sister's going to cut the cake without us.", "Chị anh chắc cắt bánh trước mất."),
    ],
}


@dataclass(frozen=True)
class Character:
    label: str
    name: str
    gender: str
    role: str
    style: str
    self_form: str
    other_form: str


@dataclass(frozen=True)
class Spec:
    doc_id: str
    group: str
    genre: str
    setting: str
    situation: str
    mood: str
    extras: str | None
    lines: int
    relation: str
    ending: str
    characters: tuple[Character, Character]


def sample_spec(group: str, seed: int, doc_id: str) -> Spec:
    rng = random.Random(f"{group}:{seed}")
    genre, settings, roles = WORLDS[group]
    relation = SIMILAR_AGE
    picked = None
    if group == "couple":
        genders, styles = ("male", "female"), ("older_male", "younger_to_male")
        forms = (("anh", "em"), ("em", "anh"))
        # A couple shares one relationship, written as "male role:female role".
        picked = rng.choice(roles).split(":")
        relation = "They are a couple."
    else:
        genders = (rng.choice(["male", "female"]), rng.choice(["male", "female"]))
        styles = (group, group)
        if group == "formal":
            titles = rng.choice([{"male": "ông", "female": "bà"}, {"male": "anh", "female": "chị"}])
            forms = (("tôi", titles[genders[1]]), ("tôi", titles[genders[0]]))
        else:
            pair = {"neutral": ("tôi", "bạn"), "casual": ("mình", "cậu"), "rough": ("tao", "mày"),
                    "epic": ("ta", "ngươi")}[group]
            forms = (pair, pair)
        if group == "rough":
            tone = rng.choice(["They are enemies.", "They are old friends who insult each other fondly."])
            relation = f"{SIMILAR_AGE} {tone}"
        if group == "epic" and rng.random() < 0.5:
            sides = rng.choice(EPIC_RANKS)
            picked = [side[0] for side in sides]
            forms = tuple(side[1:] for side in sides)
            relation = f"Their ranks differ: {picked[0]} and {picked[1]}."

    first = rng.choice(NAMES[genders[0]])
    second = rng.choice([name for name in NAMES[genders[1]] if name != first])
    picked = picked or rng.sample(roles, 2)
    characters = tuple(
        Character(label, name, gender, role, style, *form)
        for label, name, gender, role, style, form in zip("AB", (first, second), genders, picked, styles, forms)
    )
    extras = EXTRAS + [GAME_TERMS] if group in ("epic", "neutral") else EXTRAS
    return Spec(
        doc_id, group, genre, rng.choice(settings), rng.choice(SITUATIONS[group]), rng.choice(MOODS),
        rng.choice(extras),
        rng.randint(8, 14), relation, rng.choice(ENDINGS), characters,
    )


def _cast(spec: Spec) -> str:
    return "\n".join(f"- {c.label}: {c.name}, {c.gender}, {c.role}" for c in spec.characters)


def script_messages(spec: Spec) -> list[dict[str, str]]:
    extras = f"\n- Include {spec.extras}." if spec.extras else ""
    content = f"""Write an original English dialogue scene for subtitles.
Genre: {spec.genre}. Setting: {spec.setting}. Mood: {spec.mood}.
Situation: {spec.situation}.
Characters:
{_cast(spec)}
{spec.relation}
Rules:
- {spec.lines} lines, spoken English, 1 to 20 words each.
- Write as real subtitles do: contractions, short reactions and incomplete sentences.
- Speakers need not take turns: one may speak two or three lines in a row.
- The scene must make sense from start to end. Concrete details, no speeches.
- End with {spec.ending}. Do not start the last line with "Then".{extras}
- Use plain everyday wording; no witty one-liners, wordplay or elaborate metaphors.
- Do not copy lines from existing films, games or books.
Output JSON: [{{"speaker": "A", "en": "..."}}]"""
    return [{"role": "user", "content": content}]


def translate_messages(spec: Spec, script: list[dict]) -> list[dict[str, str]]:
    forms = "\n".join(
        f'- When {c.label} speaks: "I" = {c.self_form}, "you" = {c.other_form}' for c in spec.characters
    )
    examples = "\n".join(f"{en} => {vi}" for en, vi in STYLE_EXAMPLES[spec.group])
    content = f"""Translate this scene into natural spoken Vietnamese subtitles.
Characters:
{_cast(spec)}
Forms of address, fixed for the whole scene:
{forms}
Rules:
- Read the whole scene first and work out who or what "it", "them" and "we" refer to.
- Say what each line means here, in Vietnamese word order; do not mirror the English structure.
- Translate idioms, slang and figures of speech by meaning, and keep contrasts and wordplay.
- Every answer must fit the line before it.
- Use particles only where they fit the style.
- Add nothing that the English does not say.
- Avoid English-style passives such as "bị ... bởi".
- Never write two options such as "ông/bà". Choose by the character's gender.
- Keep names, placeholders and tags unchanged.
- Keep English words Vietnamese people really say (game, avatar, reset, pizza); translate the rest.
- If a line is cut off, leave it cut off.
- {STYLE_NOTES[spec.group]}
Examples of the tone wanted, from other scenes. Keep the forms of address above; do not reuse these lines:
{examples}
Output JSON, same order and count: [{{"speaker": "A", "vi": "..."}}]

Scene:
{json.dumps(script, ensure_ascii=False)}"""
    return [{"role": "user", "content": content}]


def parse_list(text: str) -> list[dict] | None:
    """The JSON list of objects inside a reply, or None if there is none."""
    start = text.find("[")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(item, dict) for item in value):
        return None
    return value


def _word(pattern: str) -> re.Pattern:
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)


# "cậu bé" is a boy and "bạn bè" are friends, not forms of address.
CAU = r"cậu(?! bé| ấy| ta| con| chủ| nhóc)"
BAN = r"(?<!người )bạn(?! bè| gái| trai| đồng| thân| cũ)"
FORBIDDEN = {
    "neutral": _word(rf"mày|tao|ngươi|{CAU}"),
    "casual": _word(r"mày|tao|ngươi|tôi"),
    "formal": _word(rf"mày|tao|ngươi|{CAU}"),
    "rough": _word(rf"ngươi|{CAU}|{BAN}"),
    "epic": _word(rf"mày|tao|{CAU}|{BAN}"),
    "older_male": _word(rf"mày|tao|ngươi|tôi|{BAN}"),
    "younger_to_male": _word(rf"mày|tao|ngươi|tôi|{BAN}"),
}
# (self form, form for the listener), used when a scene does not give its own
FORMS = {
    "older_male": ("anh", "em"),
    "younger_to_male": ("em", "anh"),
    "rough": ("tao", "mày"),
    "epic": ("ta", "ngươi"),
}
EN_I = _word(r"I|me|my|I'm|I'll|I've|I'd")
EN_YOU = _word(r"you|your|you're|you'll|you've|you'd")
CUT_OFF = ("...", "…", "-", "—")
# Particles and modern words that break the epic register.
EPIC_WORDS = _word(r"ạ|nhé|nhỉ|hả|chốt|hợp đồng|miễn phí|thông điệp|rủi ro")
CALQUE = _word(r"(?:bị|được)\b[^.?!]*\bbởi")


def check_line(en: str, vi: str, style: str, forms: tuple[str, str] | None = None) -> list[str]:
    """Names of the problems found; an empty list means the line passes."""
    vi = vi.strip()
    if not vi:
        return ["empty"]
    flags = []
    if protected_tokens(en) != protected_tokens(vi):
        flags.append("tokens")
    if re.search(r"\w/\w", vi) and not re.search(r"\w/\w", en):
        flags.append("two-options")
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]", vi):
        flags.append("foreign-script")
    if FORBIDDEN[style].search(vi):
        flags.append("wrong-pronoun")
    if en.rstrip().endswith(CUT_OFF) != vi.endswith(CUT_OFF):
        flags.append("cut-off")
    if style == "epic" and EPIC_WORDS.search(vi):
        flags.append("register")
    if CALQUE.search(vi):
        flags.append("calque")
    if style in FORMS:
        own, other = (_word(form) for form in (forms or FORMS[style]))
        only_speaker = EN_I.search(en) and not EN_YOU.search(en)
        if only_speaker and other.search(vi) and not own.search(vi):
            flags.append("swapped-roles")
    return flags


def generate_scene(spec: Spec, chat: Chat, source: str) -> list[dict] | None:
    """Records for one scene, or None when the model's answers cannot be used."""
    speakers = {character.label: character for character in spec.characters}
    script = parse_list(chat(script_messages(spec), True))
    if not script or not all(line.get("speaker") in speakers and str(line.get("en", "")).strip() for line in script):
        return None
    translation = parse_list(chat(translate_messages(spec, script), False))
    if not translation or [t.get("speaker") for t in translation] != [line["speaker"] for line in script]:
        return None

    records = []
    for position, (line, translated) in enumerate(zip(script, translation), start=1):
        character = speakers[line["speaker"]]
        en = unicodedata.normalize("NFC", str(line["en"]).strip())
        vi = unicodedata.normalize("NFC", str(translated.get("vi", "")).strip())
        flags = check_line(en, vi, character.style, (character.self_form, character.other_form))
        records.append(
            {"doc_id": spec.doc_id, "pos": position, "speaker": character.name, "en": en, "vi": vi,
             "style": character.style, "source": source, "tier": "public", "flags": flags}
        )
    return records
