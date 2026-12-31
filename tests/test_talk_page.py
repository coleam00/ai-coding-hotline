"""What the talk page shows, tested by running the page's own script in Node."""

import json
import re
import subprocess

import app as site
import pytest

from hotline import (
    FREE_SECONDS_ATTRIBUTE,
    GOODBYE_ATTRIBUTE,
    SOURCES_ATTRIBUTE,
    allowance,
)
from hotline.callers import Caller
from hotline.sources import Source, links

MAX = allowance.MAX_CALL_SECONDS
VISITOR = Caller("browser:x", "browser", "web")

FIRST = Source("abc", "Agents That Test", 725)
SECOND = Source("xyz", "Another <img src=x onerror=alert(1)> One", 4621)
FIRST_LINK = {
    "tag": "a",
    "text": "Agents That Test, at 12:05",
    "href": "https://www.youtube.com/watch?v=abc&t=725s",
    "target": "_blank",
    "rel": "noopener",
}
SECOND_LINK = FIRST_LINK | {
    "text": "Another <img src=x onerror=alert(1)> One, at 1:17:01",
    "href": "https://www.youtube.com/watch?v=xyz&t=4621s",
}

# Stands in for a browser on the talk page and for LiveKit's library. Each step is a name
# and its arguments, and what the page shows after each one is printed.
BROWSER = """
const { script, hidden, steps } = JSON.parse(require("fs").readFileSync(0));

class Element {
  constructor(tag) {
    Object.assign(this, { tag, children: [], textContent: "", hidden: false, listeners: {} });
  }
  set innerHTML(_) { throw new Error("innerHTML was set"); }
  append(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
  addEventListener(kind, listener) { this.listeners[kind] = listener; }
  setAttribute() {}
  focus() {}
  remove() {}
}

const elements = {};
const element = (id) => (elements[id] ??= new Element(id));
for (const id of hidden) element(id).hidden = true;

const rooms = [];
class Room {
  constructor() {
    Object.assign(this, { state: "disconnected", handlers: {}, remoteParticipants: new Map() });
    this.localParticipant = { publishTrack: async () => {} };
    rooms.push(this);
  }
  on(event, handler) { this.handlers[event] = handler; return this; }
  async startAudio() {}
  async connect() { this.state = "connected"; }
  disconnect() { this.state = "disconnected"; }
}

const counted = [];
let now = 1e12;
const timers = new Map();  // Those with a wait. Only the one for no answer has one.
require("vm").runInNewContext(script, {
  window: {
    LivekitClient: {
      Room,
      RoomEvent: new Proxy({}, { get: (_, name) => name }),
      DisconnectReason: { ROOM_DELETED: "room deleted" },
      createLocalAudioTrack: async () => ({ stop() {} }),
    },
  },
  document: { getElementById: element, createElement: (tag) => new Element(tag) },
  fetch: async () => ({ ok: true, json: async () => ({}) }),
  localStorage: { getItem: () => "an id", setItem() {} },
  Date: { now: () => now },
  setTimeout: (work, wait) => {
    if (!wait) return setImmediate(work);
    timers.set(timers.size + 1, work);
    return timers.size;
  },
  clearTimeout: (timer) => timers.delete(timer),
  count: (...sent) => counted.push(sent),
});

const audio = { kind: "audio", attach: () => new Element("audio"), detach: () => [] };
const actions = {
  press: (id) => element(id).listeners.click(),
  waits: (seconds) => { now += seconds * 1000; },
  // Juno's side joins with these attributes, or changes them.
  answers: (attributes) => {
    const agent = { isAgent: true, attributes };
    rooms.at(-1).remoteParticipants.set("agent", agent);
    rooms.at(-1).handlers.TrackSubscribed(audio, null, agent);
  },
  sends: (attributes, room = rooms.length - 1) =>
    rooms[room].handlers.ParticipantAttributesChanged({}, { isAgent: true, attributes }),
  drops: () => {
    rooms.at(-1).remoteParticipants.clear();
    rooms.at(-1).handlers.ParticipantDisconnected();
  },
  disconnected: (reason, room = rooms.length - 1) => rooms[room].handlers.Disconnected(reason),
  gives_up: () => { for (const work of timers.values()) work(); },
  opens: (index, kind, button) => {
    const link = element("videos").children[index].children[0];
    link.listeners[kind]?.({ button });
  },
};

const settled = () => new Promise((resolve) => setTimeout(resolve, 5));
const ids = new Map();
const idOf = (item) => ids.get(item) ?? ids.set(item, ids.size).get(item);
(async () => {
  const shown = [];
  for (const [name, ...args] of steps) {
    actions[name](...args);
    await settled();
    const items = element("videos").children;
    shown.push({
      hidden: element("named").hidden,
      links: items.map(({ children: [link] }) => (
        { tag: link.tag, text: link.textContent, href: link.href, target: link.target, rel: link.rel })),
      items: items.map(idOf),
      state: element("state").textContent,
      counted: [...counted],
      left: element("time-left").hidden ? null : element("minutes-left").textContent,
      none_left: !element("no-time-left").hidden,
    });
  }
  console.log(JSON.stringify(shown));
})();
"""

PRESS_TALK = ("press", "talk")
HANG_UP = ("press", "hang-up")
TIME_LIMIT = [
    ("sends", {FREE_SECONDS_ATTRIBUTE: "1800", GOODBYE_ATTRIBUTE: "Time is up."}),
    ("disconnected", "room deleted"),
]


def named(*sources: Source) -> dict:
    return {SOURCES_ATTRIBUTE: links(list(sources))}


def after(*steps: tuple) -> list[dict]:
    """What the talk page shows after each step."""
    page = site.app.test_client().get("/talk").text
    scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    (script,) = [script for script in scripts if "LivekitClient" in script]
    hidden = re.findall(r'<\w+ id="([\w-]+)"[^>]* hidden>', page)
    done = subprocess.run(
        ["node", "-e", BROWSER],
        input=json.dumps({"script": script, "hidden": hidden, "steps": steps}),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_each_video_juno_names_is_added_once_as_a_link_to_its_moment() -> None:
    pressed, answered, one, two, again = after(
        PRESS_TALK,
        ("answers", {}),
        ("sends", named(FIRST)),
        ("sends", named(FIRST, SECOND)),
        ("sends", named(FIRST, SECOND)),
    )

    assert pressed["hidden"] and answered["hidden"]
    assert not one["hidden"]
    assert one["links"] == [FIRST_LINK]
    assert two["links"] == [FIRST_LINK, SECOND_LINK]  # Its markup is only text.
    # A screen reader reads what is new, so what is listed must stay the same elements.
    assert (one["items"], two["items"], again["items"]) == ([0], [0, 1], [0, 1])


@pytest.mark.parametrize(
    ("ending", "says"),
    [
        ([("press", "hang-up")], "You hung up"),
        (
            [
                ("sends", named(FIRST) | {GOODBYE_ATTRIBUTE: "Time is up."}),
                ("disconnected", "room deleted"),
            ],
            "Time is up.",
        ),
        ([("disconnected", "lost")], "The connection was lost"),
        ([("drops",)], "The call dropped on Juno's side"),
    ],
)
def test_the_links_stay_after_the_call_until_a_new_one(ending, says) -> None:
    *_, ended, new, late = after(
        PRESS_TALK,
        ("answers", named(FIRST)),
        *ending,
        PRESS_TALK,
        ("sends", named(FIRST, SECOND), 0),
    )

    assert says in ended["state"]
    assert (ended["hidden"], ended["links"]) == (False, [FIRST_LINK])
    assert (new["hidden"], new["links"]) == (True, [])
    assert (late["hidden"], late["links"]) == (True, [])


def test_opening_a_link_is_counted_without_saying_which() -> None:
    *_, clicked, middle, right = after(
        PRESS_TALK,
        ("answers", named(FIRST)),
        ("opens", 0, "click", 0),
        ("opens", 0, "auxclick", 1),
        ("opens", 0, "auxclick", 2),
    )

    assert clicked["counted"] == [["/talk/video-open"]]
    assert middle["counted"] == [["/talk/video-open"]] * 2
    assert right["counted"] == middle["counted"]


def test_new_links_are_announced_by_a_region_that_is_always_there() -> None:
    page = site.app.test_client().get("/talk").text

    assert re.search(r'<div aria-live="polite">\s*<div id="named" hidden>', page)


def free(seconds: int | str) -> dict:
    return {FREE_SECONDS_ATTRIBUTE: str(seconds)}


def says_nothing_of_time(shown: dict) -> bool:
    return shown["left"] is None and not shown["none_left"]


@pytest.mark.parametrize(
    ("seconds", "ending", "says", "left"),
    [
        (35, [HANG_UP], "You hung up. Talk again any time.", "29 minutes"),
        # The goodbye runs past the limit, but a call never counts for more than that.
        (607, TIME_LIMIT, "Time is up.", "20 minutes"),
        (300, [("disconnected", "lost")], "The connection was lost", "25 minutes"),
        (300, [("drops",)], "The call dropped on Juno's side", "25 minutes"),
    ],
)
def test_however_a_call_ends_the_free_time_left_shows_until_the_next_one(
    seconds, ending, says, left
) -> None:
    opened, *during, ended, new, late_number, late_end = after(
        PRESS_TALK,
        ("answers", free(1800)),
        ("waits", seconds),
        *ending,
        PRESS_TALK,
        ("sends", free(1800), 0),
        ("disconnected", "lost", 0),
    )

    assert all(says_nothing_of_time(shown) for shown in (opened, *during))
    assert says in ended["state"]
    assert (ended["left"], ended["none_left"]) == (left, False)
    for shown in (new, late_number, late_end):
        assert says_nothing_of_time(shown)


def test_running_out_of_free_time_says_so_until_the_next_call() -> None:
    *_, ended, new = after(
        PRESS_TALK,
        ("answers", free(300)),
        ("waits", 307),
        ("disconnected", "room deleted"),
        PRESS_TALK,
    )

    assert (ended["left"], ended["none_left"]) == (None, True)
    assert says_nothing_of_time(new)


@pytest.mark.parametrize("seconds", [0, 45])
def test_a_call_refused_at_the_start_says_there_is_no_free_time(seconds) -> None:
    # The disclosure is heard before the number is known.
    *_, ended = after(
        PRESS_TALK,
        ("answers", {}),
        ("sends", free(seconds)),
        ("waits", 5),
        HANG_UP,
    )

    # Not "Talk again any time", which wouldn't be true.
    assert ended["state"] == "You hung up."
    assert (ended["left"], ended["none_left"]) == (None, True)


def test_a_call_juno_never_answered_says_nothing_of_free_time() -> None:
    *_, ended = after(PRESS_TALK, ("sends", free(1800)), ("waits", 20), ("gives_up",))

    assert "Juno didn't pick up" in ended["state"]
    assert says_nothing_of_time(ended)


@pytest.mark.parametrize(
    "sent",
    [
        [],  # An older agent.
        [free("")],  # An outage.
        [free(1800), free("")],  # An access code, which takes the number back.
        [free(0), {}],  # The same, when LiveKit drops an emptied attribute.
    ],
)
def test_without_a_number_the_page_works_as_before(sent) -> None:
    *_, ended = after(
        PRESS_TALK, ("answers", {}), *(("sends", each) for each in sent), HANG_UP
    )

    assert ended["state"] == "You hung up. Talk again any time."
    assert says_nothing_of_time(ended)


@pytest.mark.parametrize(("used", "length"), [(1700, 1), (1679, 61), (1680, 61)])
def test_the_page_promises_what_the_next_call_is_granted(used, length) -> None:
    now = allowance.grant(VISITOR, used, MAX)
    *_, ended = after(
        PRESS_TALK,
        ("answers", free(now.free_left)),
        ("waits", length),
        ("disconnected", "room deleted"),
    )

    following = allowance.grant(VISITOR, used + length, MAX)
    assert ended["none_left"] == (following.seconds == 0)
    if following.seconds:
        assert ended["left"] == f"{following.free_left // 60} minute"


def test_free_time_is_announced_once_and_links_to_the_pack() -> None:
    page = site.app.test_client().get("/talk").text
    # One region that is always there. Only what is inside it is hidden.
    region = re.search(r'<div aria-live="polite">(.*?)<div id="audio">', page, re.S)[1]

    assert re.findall(r'<\w+ id="([\w-]+)" hidden>', region) == [
        "time-left",
        "no-time-left",
    ]
    assert re.findall(r'<a href="(.*?)"', region) == ["/pricing", "/pricing"]
