import numpy as np
import pytest
from conftest import turns

import videos
from videos import CHATGPT_PLAN, Videos, correct_names, passages, spoken_moment


def lines(*texts: str, every: int = 60) -> list:
    """Caption lines, each long enough to be a passage of its own."""
    return [[i * every, f"{text} " + "um " * 150] for i, text in enumerate(texts)]


def video(video_id: str, *texts: str, published: str = "2026-01-01") -> dict:
    return {
        "id": video_id,
        "title": f"Title of {video_id}",
        "published": published,
        "duration": len(texts) * 60,
        "lines": lines(*texts),
    }


def index(monkeypatch, *items: dict) -> Videos:
    """An index where meaning says nothing, so keywords alone decide."""
    monkeypatch.setattr(videos, "embed_query", lambda query: np.zeros(2))
    return Videos(
        list(items), [np.zeros((len(passages(v["lines"])), 2)) for v in items]
    )


def test_a_passage_starts_when_its_first_line_is_said() -> None:
    half = "word " * 75
    captions = [[3.5, half], [9.0, half], [20.2, half], [31.0, "the end"]]

    assert [start for start, _ in passages(captions)] == [3.5, 20.2]
    assert passages(captions)[1][1].endswith("the end")


def test_a_few_closing_words_are_not_a_passage_of_their_own() -> None:
    captions = [[0.0, "word " * 150], [60.0, "bye"]]

    assert [start for start, _ in passages(captions)] == [0.0]
    assert passages(captions)[0][1].endswith("bye")


@pytest.mark.parametrize(
    ("heard", "right"),
    [
        ("I use cloud code daily", "I use Claude code daily"),
        ("Cloud\nDesktop, clod agent SDK", "Claude\nDesktop, Claude agent SDK"),
        ("in your cloud.md file", "in your CLAUDE.md file"),
        ("I use CloudCode daily", "I use Claude Code daily"),
        ("Ciro, Curo, Kuro or Kirao", "Kiro, Kiro, Kiro or Kiro"),
        ("What are Kira's weak points?", "What are Kiro's weak points?"),
        ("Arcon's site is arcon.diy", "Archon's site is Archon.diy"),
        ("Superbase and Olama", "Supabase and Ollama"),
        ("GBT-5, gbt4 or GBT40 Mini", "GPT-5, GPT4 or GPT40 Mini"),
        ("chat GBT, chatGBT", "chat GPT, ChatGPT"),
        ("go to ChatGBT.com or chatgbt .com", "go to chatgpt.com or chatgpt .com"),
        ("Codext 5.5", "Codex 5.5"),
        ("-r requirements.text", "-r requirements.txt"),
        ("a requirements. text file", "a requirements.txt file"),
        ("my requirements dot text", "my requirements.txt"),
        ("robots.text or robots dot text", "robots.txt or robots.txt"),
        ("add /llms.text", "add /llms.txt"),
        ("LLMs.text, lms.text", "llms.txt, llms.txt"),
        ("llms dot text", "llms.txt"),
        ("LLMs-full.text, LLMs full.text", "llms-full.txt, llms-full.txt"),
        ("llms-dashful.text", "llms-full.txt"),
        ("LLMs-dashfold.text", "llms-full.txt"),
        ("LLM's-ful.text", "llms-full.txt"),
        ("LMs-text.full", "llms-full.txt"),
        ("the .cloud folder", "the .claude folder"),
        ("in .cloud/agents", "in .claude/agents"),
        ("our.cloud agents folder", "our.claude agents folder"),
        ("my dot\ncloud slash skills", "my dot\nclaude slash skills"),
        (".clod slash skills", ".claude slash skills"),
        ("within .clowd skills", "within .claude/skills"),
        ("Clowd Code reads clowd.md", "Claude Code reads CLAUDE.md"),
        (".cloudsettings.json", ".claude/settings.json"),
        ("the Dynamis community", "the Dynamous community"),
        ("in Dymus", "in Dynamous"),
        ("go to dynamis.ai", "go to Dynamous.ai"),
        ("chat.dimest.ai", "chat.Dynamous.ai"),
        ("the Dynamics community", "the Dynamous community"),
        ("Dynamo\ncommunity", "Dynamous\ncommunity"),
    ],
)
def test_misheard_names_are_corrected(heard, right) -> None:
    assert correct_names(heard) == right
    assert correct_names(right) == right


@pytest.mark.parametrize(
    "text",
    [
        "push it to the cloud",
        "cloud hosting on Google Cloud",
        "Google Cloud Code",
        "claw code",
        "these are the requirements. Text me",
        "We compare LLMs. Text me",
        "LLM, text to speech",
        "it crawls an LLM's text",
        "print(response.text)",
        "example.cloud/pricing",
        "example dot cloud",
        "a .cloud domain",
        "our.cloud.google.com",
        "It runs there. Cloud hosting is next",
        ".github/workflows",
        "team dynamics",
        "a dynamic system prompt",
        "a dynamo",
        "a dime a dozen",
        "DynaChat",
        "Dinamo engine",
        "Codexus",
    ],
)
def test_words_that_can_mean_something_else_are_left_alone(text) -> None:
    assert correct_names(text) == text


@pytest.mark.parametrize(
    ("words", "is_plan"),
    [
        ("Can I use my ChatGPT plan with it?", True),
        ("Do ChatGPT plans work with it?", True),
        ("I have a ChatGPT subscription", True),
        ("Are ChatGPT subscriptions supported?", True),
        ("Does ChatGPT Plus work with it?", True),
        ("I'm on ChatGPT Pro", True),
        ("my Chat GPT Plus subscription", True),
        ("I pay for ChatGPT, is that enough?", True),
        ("I'm subscribed to ChatGPT", True),
        ("How do I plan with ChatGPT?", False),
        ("ChatGPT can plan it", False),
        ("Can ChatGPT plan my project?", False),
        ("Is ChatGPT plus Claude Code a good mix?", False),
        ("Would my Claude Pro plan cover it?", False),
        ("my ChatGPT project", False),
    ],
)
def test_what_counts_as_a_chatgpt_plan(words, is_plan) -> None:
    assert bool(CHATGPT_PLAN.search(words)) == is_plan


def test_vectors_that_do_not_match_the_captions_are_refused() -> None:
    with pytest.raises(ValueError, match="refresh_videos"):
        Videos([video("a", "one", "two")], [np.zeros((1, 2))])


@pytest.mark.parametrize(
    "query", ['what\'s "Archon"?', "archon AND (", "NEAR archon* -x:y", "ARCHON!!!"]
)
def test_punctuation_does_not_break_keyword_search(monkeypatch, query) -> None:
    found = index(monkeypatch, video("a", *["filler"] * 40), video("b", "archon"))

    assert "b" in [hit["video_id"] for hit in found.search(query)]


def test_a_passage_says_who_speaks_when_it_is_not_only_cole(monkeypatch) -> None:
    shared = video("a", "opening", "handover", "talk")
    # The middle passage in two lines, so that Ada starts inside it.
    shared["lines"][1:2] = [[60, "handover " + "um " * 75], [90, "hi " + "um " * 75]]
    shared["speakers"] = [[0, "Cole"], [90, "Ada, a guest"]]
    found = index(monkeypatch, shared, video("b", "solo"))

    assert [[who for who, _ in turns(hit["text"])] for hit in found.read("a", 0)] == [
        ["Cole"],
        ["Cole", "Ada, a guest"],
        ["Ada, a guest"],
    ]


def test_each_name_stands_right_before_that_persons_words(monkeypatch) -> None:
    shared = video("a", "talk")
    shared["lines"] = [[2, "hello there"], [5, "so"], [9, "thanks"], [12, "me again"]]
    either = "Cole or Ada, a guest"
    shared["speakers"] = [[0, "Cole"], [7, "Ada, a guest"], [12, either]]

    [hit] = index(monkeypatch, shared).read("a", 0)
    assert hit["text"] == (
        "[Cole:] hello there so\n[Ada, a guest:] thanks\n"
        f"[{videos.UNCLEAR_SPEAKER}:] me again"
    )


def test_only_a_passage_with_an_unclear_speaker_carries_the_warning(
    monkeypatch,
) -> None:
    shared = video("a", "clear", "unclear", "clear again")
    shared["speakers"] = [[0, "Cole"], [60, "Cole or Ada, a guest"], [120, "Cole"]]

    read = index(monkeypatch, shared).read("a", 0)
    assert ["warning" in hit for hit in read] == [False, True, False]


def test_a_search_inside_a_video_starts_each_passage_with_a_whole_sentence(
    monkeypatch,
) -> None:
    """One started with "plan? I think yes", without what the yes was about."""
    talk = video("a", "zebra", "plan? I think yes.", "lion", "end")
    # The question is at the end of the passage before.
    talk["lines"][0] = [0, "zebra " + "um " * 143 + "right."]
    talk["lines"].insert(1, [59, "Is it slower on the lower"])
    found = index(monkeypatch, talk)

    [hit] = [h for h in found.search("plan", video_id="a") if "I think" in h["text"]]
    assert hit["text"].startswith("[Cole Medin:] Is it slower on the lower plan? I")
    assert hit["start_seconds"] == 60
    # Not when the sentence starts too far back, as in captions without punctuation.
    [hit] = [h for h in found.search("lion", video_id="a") if h["start_seconds"] == 120]
    assert hit["text"].startswith("[Cole Medin:] lion")


def test_words_that_a_later_video_takes_back_come_with_what_it_says(
    monkeypatch,
) -> None:
    """Whichever search finds them, or the LLM gives them as current."""
    older = video("a", "setup", "price", "goodbye")
    older["taken_back"] = [[60, 61, "the price", "the date", "b", 70]]
    later = video("b", "hello", "correction", published="2026-06-01")
    both = index(monkeypatch, older, later)

    [_, price, goodbye] = both.read("a", 60)
    assert price["taken_back_later"] == both.read("b", 60)[1]
    assert price["warning"] == videos.TAKEN_BACK_WARNING.format(
        about="the price", holds="the date"
    )
    assert not {"taken_back_later", "warning"} & goodbye.keys()
    assert any("taken_back_later" in hit for hit in both.search("price"))


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        (
            "go to Dynamous.ai to",
            "go to the Dynamous website (he gives its address here) to",
        ),
        ("open chat.Dynamous.ai now", "open a Dynamous web address now"),
        ("open coach.Dynamous .ai now", "open a Dynamous web address now"),
        ("mail coal@Dynamous.ai now", "mail a Dynamous web address now"),
        ("Dynamous AI Mastery", "Dynamous AI Mastery"),
        ("I run Dynamous. AI is big", "I run Dynamous. AI is big"),
        ("Supabase.com has it", "Supabase.com has it"),
        ("type requirements.txt there", "type requirements.txt there"),
    ],
)
def test_the_dynamous_address_is_left_out_whatever_finds_it(
    monkeypatch, said, shown
) -> None:
    older = video("a", "price")
    older["taken_back"] = [[0, 1, "the price", "the date", "b", 0]]
    found = index(monkeypatch, older, video("b", said, published="2026-06-01"))

    [price] = found.read("a", 0)
    for hit in (
        found.search(said, video_id="b")[0],
        found.search_recent(said)[0],
        found.read("b", 0)[0],
        price["taken_back_later"],
    ):
        assert hit["text"].startswith(f"[Cole Medin:] {shown} um")


def test_a_passage_is_still_found_by_the_address_it_no_longer_shows(
    monkeypatch,
) -> None:
    found = index(monkeypatch, video("a", "hello"), video("b", "go to Dynamous.ai"))

    assert found.search("dynamous.ai")[0]["video_id"] == "b"


def test_a_video_of_cole_alone_names_him_too(monkeypatch) -> None:
    [hit] = index(monkeypatch, video("a", "solo")).read("a", 0)

    assert hit["text"] == " ".join(["[Cole Medin:]", "solo", *["um"] * 150])


def test_a_query_of_only_common_words_still_searches(monkeypatch) -> None:
    assert index(monkeypatch, video("a", "one")).search("what is it?")


def test_the_best_video_gets_four_more_hits_after_the_varied_ones(monkeypatch) -> None:
    # Fewer mentions rank lower, so the best passages are the first ones of "a".
    best = video("a", *["archon " * count for count in (9, 8, 7, 6, 5, 4, 3)])
    others = [video(id_, "archon", "other") for id_ in "bcd"]
    found = index(monkeypatch, best, *others)

    hits = [(hit["video_id"], hit["start_seconds"]) for hit in found.search("archon")]
    assert hits[:3] == [("a", 0), ("a", 60), ("a", 120)]
    assert len({id_ for id_, _ in hits[3:5]} & {"b", "c", "d"}) == 2
    assert hits[5:] == [("a", 180), ("a", 240), ("a", 300), ("a", 360)]


def test_naming_a_thing_also_finds_its_folder(monkeypatch) -> None:
    # The first two fill the results: their words fit better than the last two's do.
    texts = {"a": ["skill put"] * 9, "b": ["put"] * 3}
    texts |= {"folder": [".claude/skills"], "wrong": ["folder .claude/commands"]}
    items = [video(id_, *said) for id_, said in texts.items()]
    items.append(video("closest", "other"))
    vectors = [np.zeros((len(v["lines"]), 2)) for v in items]
    vectors[-1][0] = [0.01, 0]
    monkeypatch.setattr(videos, "embed_query", lambda query: np.array([1, 0]))
    found = Videos(items, vectors)

    def videos_for(query: str) -> list[str]:
        return [hit["video_id"] for hit in found.search(query)]

    # The folder, then the nine it finds anyway, whatever is asked about a skill. And
    # never the folder of something else.
    for question in ("Why do I put a skill there?", "Where do I put a skill?"):
        assert videos_for(question) == ["folder", *"aaabbaaa", "closest"]
        marked = [hit.get("only_for_folder", False) for hit in found.search(question)]
        assert marked == [True] + [False] * 9
    # Once and unmarked, when it is among the others.
    also_found = found.search("Is .claude/skills for a skill?")
    assert [hit["video_id"] for hit in also_found].count("folder") == 1
    assert not any("only_for_folder" in hit for hit in also_found)
    assert not any("moved_for_folder" in hit for hit in also_found)  # It is the best.
    # The passage writes the folder, so it carries no line that gives it.
    assert not any("folder" in hit for hit in also_found)
    # No passage names a folder for hooks.
    assert not {"folder", "wrong"} & set(videos_for("Where do I put a hook?"))


def test_a_folder_said_in_two_parts_is_found_and_carries_its_path(monkeypatch) -> None:
    parts = video("parts", "")
    parts["lines"] = [
        [0, "within your .claude folder, you create another"],
        [5, "folder called commands, " + "um " * 150],
    ]
    # Whose folder this is isn't said, and its words fit the question best.
    other = video("other", "slash commands go in a folder called commands")
    first, *others = index(monkeypatch, other, parts).search(
        "Where do my slash commands go?"
    )

    assert first["video_id"] == "parts"
    assert first["moved_for_folder"]
    assert "`.claude/commands`" in first["folder"]
    assert [hit["video_id"] for hit in others] == ["other"]
    assert not any("folder" in hit for hit in others)


# With this many passages before it, the one after a hit isn't a hit itself.
FILLER = ["filler"] * 10


def test_a_hit_runs_on_into_the_next_passage(monkeypatch) -> None:
    one = video("a", *FILLER, "archon", "answer", "after")
    # The answer's passage in short lines, so that the run-on stops inside it.
    one["lines"][11:12] = [[660 + i, f"answer{i} " + "um " * 19] for i in range(8)]
    found = index(monkeypatch, one)

    [(_, text)] = turns(found.search("archon")[0]["text"])
    assert text.startswith("archon")
    assert "answer2" in text
    assert "answer3" not in text
    # Reading returns the next passage anyway.
    assert "answer0" not in found.read("a", 600)[1]["text"]


def test_a_hit_does_not_run_on_into_another_hit(monkeypatch) -> None:
    found = index(monkeypatch, video("a", *FILLER, "archon one", "archon two", "end"))

    texts = [hit["text"] for hit in found.search("archon")]
    assert [text for text in texts if "one" in text and "two" in text] == []
    assert len([text for text in texts if "two" in text and "end" in text]) == 1


def test_a_hit_does_not_run_on_past_the_end_of_its_video(monkeypatch) -> None:
    found = index(monkeypatch, video("a", *FILLER, "archon"), video("b", "other"))

    [(_, text)] = turns(found.search("archon", video_id="a")[0]["text"])
    assert set(text.split()) == {"archon", "um"}


def test_a_guest_heard_only_where_a_hit_runs_on_is_named(monkeypatch) -> None:
    shared = video("a", *FILLER, "archon", "guest", "talk")
    shared["speakers"] = [[0, "Cole"], [660, "Ada, a guest"], [720, "Bo, a guest"]]
    found = index(monkeypatch, shared)

    # The passage before matches as well, because it runs on into this one.
    [hit] = [hit for hit in found.search("archon") if hit["start_seconds"] == 600]
    cole, ada = turns(hit["text"])
    assert (cole[0], cole[1].split()[0]) == ("Cole", "archon")
    assert (ada[0], ada[1].split()[0]) == ("Ada, a guest", "guest")
    assert [who for who, _ in turns(found.read("a", 600)[1]["text"])] == ["Cole"]


def test_lines_that_share_a_second_are_not_repeated(monkeypatch) -> None:
    shared = video("a", *FILLER, "archon", "next")
    # The hit's last line is said in the same second as the next passage's first.
    shared["lines"][10:11] = [[600, "archon " + "um " * 148], [660, "last words"]]
    shared["speakers"] = [[0, "Cole"], [660, "Ada, a guest"]]
    found = index(monkeypatch, shared)

    [hit] = [hit for hit in found.search("archon") if hit["start_seconds"] == 600]
    cole, ada = turns(hit["text"])
    assert cole[1].split()[0] == "archon"
    assert ada[1].startswith("last words next")


def test_a_guests_name_finds_what_the_guest_said(monkeypatch) -> None:
    shared = video("a", *FILLER, "talk", *FILLER)
    shared["speakers"] = [[0, "Cole Medin"], [600, "Ada Park, a guest"], [660, "Cole"]]
    found = index(monkeypatch, video("b", *FILLER), shared)

    assert found.search("What did Ada say?")[0]["start_seconds"] == 600


def crowded(monkeypatch, *speakers: str) -> Videos:
    """An index where Cole's words fill the results, on the topic and with every name. In
    "b" each of `speakers` says one passage that isn't about it. The one closest in meaning
    is another, the last of "c"."""
    topic = "archon ada park bo holt lee viewer chat"
    talk = video("b", *["talk"] * len(speakers))
    talk["speakers"] = [[i * 60, who] for i, who in enumerate(speakers)]
    items = [video("a", *[topic] * 12), talk, video("c", topic, topic, "else")]
    vectors = [np.zeros((len(v["lines"]), 2)) for v in items]
    vectors[-1][-1] = [0.01, 0]
    monkeypatch.setattr(videos, "embed_query", lambda query: np.array([1, 0]))
    return Videos(items, vectors)


CLOSEST = ("c", 120)


def places(found: Videos, query: str) -> list[tuple[str, int]]:
    return [(hit["video_id"], hit["start_seconds"]) for hit in found.search(query)]


@pytest.mark.parametrize(
    ("query", "guests"),
    [
        ("Does Ada Park use Archon?", [("b", 60)]),
        ("What is Ada Park's Archon setup?", [("b", 60)]),
        ("Does Bo Holt Lee use Archon?", [("b", 120)]),
        ("Do Ada Park and Bo Holt-Lee use Archon?", [("b", 60), ("b", 120)]),
    ],
)
def test_a_strong_topic_does_not_hide_the_guests_a_question_names(
    monkeypatch, query, guests
) -> None:
    found = crowded(
        monkeypatch, "Cole Medin", "Ada Park, a guest", "Bo Holt-Lee, a guest"
    )

    hits = places(found, query)
    assert len(hits) == 9
    assert {CLOSEST, *guests} <= set(hits)
    assert ("b", 0) not in hits


@pytest.mark.parametrize(
    ("speaker", "query"),
    [
        ("Ada Park, a guest", "Does Ada use Archon?"),
        ("Ada Park, a guest", "Does Ada Parker use Archon?"),
        ("Ada Park, a guest", "Does Priya Lindqvist use Archon?"),
        ("Cole Medin", "Does Cole Medin use Archon?"),
        ("Ada Park, in a clip Cole plays", "Does Ada Park use Archon?"),
        ("a viewer in the chat", "Does a viewer in the chat use Archon?"),
    ],
)
def test_only_a_guest_named_in_full_is_given_a_place(
    monkeypatch, speaker, query
) -> None:
    hits = places(crowded(monkeypatch, speaker), query)

    assert ("b", 0) not in hits
    assert hits[-1] == CLOSEST


def many_videos(monkeypatch, best: dict, *others: tuple[str, float, str]) -> Videos:
    """An index where meaning alone decides. The passages of `best` fill the results, and
    each of `others` is a video's id, how far its best passage scores below them and its
    date."""
    items = [best]
    vectors = [np.array([[1.0, 0]] * len(best["lines"]))]
    for id_, below, published in others:
        items.append(video(id_, "talk", "talk", published=published))
        vectors.append(np.array([[1 - below, 0], [0.5, 0]]))
    order = sorted(range(len(items)), key=lambda i: items[i]["published"])
    monkeypatch.setattr(videos, "embed_query", lambda query: np.array([1, 0]))
    return Videos([items[i] for i in order], [vectors[i] for i in order])


NOW, LONG_AGO = "2026-01-01", "2024-01-01"
# These two take the places that the best video's three passages leave.
SHOWN = [("shown", 0.01, NOW), ("shown too", 0.02, NOW)]
CLOSE_ONES = [(f"close {i}", 0.03 + i / 100, NOW) for i in range(4)]
TOP = [("best", 0), ("best", 60), ("best", 120), ("shown", 0), ("shown too", 0)]
MORE_OF_THE_BEST = [("best", 180), ("best", 240), ("best", 300), ("best", 360)]


def test_a_video_that_fills_the_results_leaves_places_to_others(monkeypatch) -> None:
    best = video("best", *["talk"] * 10)
    others = [("old", 0.025, LONG_AGO), *SHOWN, *CLOSE_ONES, ("fifth", 0.08, NOW)]
    found = many_videos(monkeypatch, best, *others)

    assert places(found, "?") == [*TOP, *((id_, 0) for id_, *_ in CLOSE_ONES)]


def test_the_best_video_keeps_the_places_that_others_leave(monkeypatch) -> None:
    best = video("best", *["talk"] * 10)
    found = many_videos(monkeypatch, best, *SHOWN, *CLOSE_ONES[:3])

    others = [(id_, 0) for id_, *_ in CLOSE_ONES[:3]]
    assert places(found, "?") == [*TOP, MORE_OF_THE_BEST[0], *others]


@pytest.mark.parametrize(
    ("published", "last"),
    [
        (NOW, ("far", 0.1, NOW)),
        (NOW, ("old", 0.05, LONG_AGO)),
        # Juno says that an answer is about an older version when only old videos have it.
        (LONG_AGO, CLOSE_ONES[-1]),
    ],
)
def test_the_best_video_keeps_the_places_when_few_others_are_close(
    monkeypatch, published, last
) -> None:
    best = video("best", *["talk"] * 10, published=published)
    found = many_videos(monkeypatch, best, *SHOWN, *CLOSE_ONES[:2], last)

    assert places(found, "?") == [*TOP, *MORE_OF_THE_BEST]


def test_the_best_video_keeps_the_places_when_no_video_fills_the_results(
    monkeypatch,
) -> None:
    best = video("best", *["talk"] * 10)
    # Its first two passages take places and "close 0" the fifth, so four others are close.
    found = many_videos(monkeypatch, best, *SHOWN, *CLOSE_ONES, ("fifth", 0.08, NOW))
    rows = range(*found._rows["best"])
    found._vectors[rows[2:]] = [0.5, 0]

    hits = places(found, "?")
    assert hits[:2] == TOP[:2]
    assert hits[5:] == [("best", 120), *MORE_OF_THE_BEST[:3]]


@pytest.mark.parametrize("after", [[], [[900, "Ada Park, a guest"]]])
@pytest.mark.parametrize("reader", ["Cole Medin", "Ada Park, a guest"])
def test_marking_what_is_read_aloud_does_not_move_the_results(
    monkeypatch, reader, after
) -> None:
    def results(speakers: list) -> list[tuple[str, int]]:
        stream = video("a", *FILLER, "message", *FILLER) | {"speakers": speakers}
        others = [video("b", "chat"), video("c", "viewer"), video("d", "web page")]
        found = index(monkeypatch, stream, *others)
        # Unclear marks reach the LLM as "someone in the video", and would match "someone".
        # "Ada" matches a guest's turn, also where it is all viewers' messages.
        hits = found.search(
            "Did Ada, someone, a viewer in the chat or a web page say it?"
        )
        return [(hit["video_id"], hit["start_seconds"]) for hit in hits]

    turn = [[0, "Cole Medin"], [540, reader]]
    chat = "a viewer in the chat"
    marks = [
        *turn,
        [600, chat],
        [660, f"{reader} or {chat}"],
        [720, "a web page Cole reads aloud"],
        [780, reader],
    ]
    assert results(marks + after) == results(turn + after)


@pytest.mark.parametrize("query", ["my AGENTS.md file", "my AGENTS dot MD file"])
def test_a_file_name_is_searched_as_one_word(monkeypatch, query) -> None:
    others = [video(id_, "agents " * 9, "md agents") for id_ in "bcd"]
    found = index(monkeypatch, *others, video("a", "agents.md"))

    assert found.search(query)[0]["video_id"] == "a"


def test_searching_one_video_stays_inside_it(monkeypatch) -> None:
    # As many passages as an ordinary search returns.
    found = index(
        monkeypatch, video("a", *["archon"] * 10), video("b", *["other"] * 10)
    )

    hits = found.search("archon", video_id="b")
    assert [hit["video_id"] for hit in hits] == ["b"] * 9
    with pytest.raises(ValueError):
        found.search("archon", video_id="nope")


def test_latest_looks_only_inside_the_newest_video(monkeypatch) -> None:
    old = video("old", *["archon"] * 3, published="2026-01-01")
    new = video("new", *["other"] * 3, published="2026-01-02")

    found = index(monkeypatch, old, new)
    hits = found.search("archon", latest=True)

    assert [hit["video_id"] for hit in hits] == ["new"] * 3
    # An ordinary search says which passages are from the newest video.
    for hit in found.search("archon other"):
        assert hit["is_newest_video"] == (hit["video_id"] == "new")


@pytest.mark.parametrize(
    ("said", "query", "where", "for_codex"),
    [
        ("Codex works", "Can it use OpenAI models?", {"video_id": "new"}, True),
        ("Codex works", "Can I run it with GPT?", {"video_id": "new"}, True),
        ("Codex works", "Is GPT-6 supported?", {"video_id": "new"}, True),
        ("Codex works", "Does it work with ChatGPT?", {"video_id": "new"}, True),
        ("Codex works", "Can it use Open AI models?", {"latest": True}, True),
        ("Codex works", "Which agents does it support?", {"video_id": "new"}, False),
        # The video has the caller's own word, or nothing to offer for it.
        ("OpenAI made Codex", "Can it use OpenAI?", {"video_id": "new"}, False),
        ("Claude works", "Can it use OpenAI?", {"video_id": "new"}, False),
        ("Codex works", "Can I use my ChatGPT plan?", {}, True),
        # Among all the videos, some say OpenAI.
        ("Codex works", "Can it use OpenAI models?", {}, False),
    ],
)
def test_openai_is_looked_for_as_codex_where_a_video_never_says_openai(
    monkeypatch, said, query, where, for_codex
) -> None:
    found = index(
        monkeypatch,
        video("old", "other", published="2026-01-01"),
        video("new", said, published="2026-01-02"),
    )
    searched = []
    monkeypatch.setattr(
        videos, "embed_query", lambda words: searched.append(words) or np.zeros(2)
    )

    found.search(query, **where)

    assert searched == [f"Codex subscription: {query}" if for_codex else query]


def test_a_question_about_openai_in_an_unknown_video_is_refused(monkeypatch) -> None:
    with pytest.raises(ValueError, match="no video"):
        index(monkeypatch, video("a", "Codex")).search("OpenAI", video_id="nope")


def test_recent_passages_are_found_past_old_ones_that_fit_better(monkeypatch) -> None:
    old = video("old", *["docker"] * 12, published="2025-01-01")
    found = index(monkeypatch, old, video("new", "docker here", published="2026-06-01"))

    assert {hit["video_id"] for hit in found.search_recent("docker")} == {"new"}


def test_a_video_says_roughly_when_it_came_out_and_if_it_is_old(monkeypatch) -> None:
    found = index(
        monkeypatch,
        video("old", "archon", published="2024-12-01"),
        video("recent", "archon", published="2025-03-01"),
        video("new", "archon", published="2026-01-01"),
    )

    assert [found.published(id_) for id_ in ("old", "recent", "new")] == [
        "2024-12, an old video",
        "2025-03",
        "2026-01",
    ]


@pytest.mark.parametrize(
    ("text", "tools"),
    [
        ("Archon", ["Archon"]),
        ("archon MCP server", ["Archon"]),
        ("The OFFICIAL Archon Guide", ["Archon"]),
        ("Bolt", ["Bolt"]),
        ("From Bolt to Archon", ["Archon", "Bolt"]),
        ("Archons", []),
        ("Codex", []),  # Only old videos say so.
        ("Open WebUI", []),  # One video, and it means something else.
        ("Cursor", []),
        ("The One Way to Build", []),  # "The old way" is no tool.
        ("", []),
    ],
)
def test_a_tool_is_replaced_when_newer_videos_speak_of_the_old_one(
    monkeypatch, text, tools
) -> None:
    newer = "the old Archon, an old version of Bolt, my old Cursor, the old one, the old way"
    found = index(
        monkeypatch,
        video("old", "the old Codex", published="2024-01-01"),
        video("old too", "the old Codex", published="2024-01-02"),
        video("new", newer, published="2026-01-01"),
        video(
            "newest",
            newer,
            "my old version of Open Claw, the old Bolt Cloud",
            published="2026-01-02",
        ),
    )

    assert found.replaced(text) == tools


def test_reading_starts_one_passage_early_and_covers_four_minutes(monkeypatch) -> None:
    texts = [f"part{i}" for i in range(12)]
    read = index(monkeypatch, video("a", *texts)).read("a", 185)

    said = [words for hit in read for _, words in turns(hit["text"])]
    assert [words.split()[0] for words in said] == texts[2:8]
    assert [hit["start_seconds"] for hit in read] == [120, 180, 240, 300, 360, 420]


@pytest.mark.parametrize("place", [("nope", 0), ("a", -1), ("a", 9999)])
def test_reading_outside_the_videos_is_refused(monkeypatch, place) -> None:
    with pytest.raises(ValueError):
        index(monkeypatch, video("a", "one", "two")).read(*place)


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (10, "right at the start"),
        (65, "about 1 minute in"),
        (725, "about 12 minutes in"),
        (3600, "about 1 hour in"),
        (7500, "about 2 hours and 5 minutes in"),
    ],
)
def test_moments_are_worded_for_speech(seconds, said) -> None:
    assert spoken_moment(seconds) == said
