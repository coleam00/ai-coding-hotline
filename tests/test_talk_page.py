"""What the talk page shows, tested by running the page's own script in Node."""

import json
import re
import subprocess

import app as site
import pytest

from hotline import FREE_SECONDS_ATTRIBUTE, GOODBYE_ATTRIBUTE, allowance
from hotline.callers import Caller

MAX = allowance.MAX_CALL_SECONDS
VISITOR = Caller("browser:x", "browser", "web")

# Stands in for a browser on the talk page and for LiveKit's library. Each step is a name
# and its arguments, and what the page shows after each one is printed.
BROWSER = """
const { script, hidden, steps } = JSON.parse(require("fs").readFileSync(0));

class Element {
  constructor(tag) {
    Object.assign(this, { tag, children: [], textContent: "", hidden: false, listeners: {} });
  }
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
};

const settled = () => new Promise((resolve) => setTimeout(resolve, 5));
(async () => {
  const shown = [];
  for (const [name, ...args] of steps) {
    actions[name](...args);
    await settled();
    shown.push({
      state: element("state").textContent,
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


@pytest.fixture(scope="module")
def page() -> str:
    return site.app.test_client().get("/talk").text


@pytest.fixture(scope="module")
def after(page):
    """What the talk page shows after each step."""
    scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    (script,) = [script for script in scripts if "LivekitClient" in script]
    hidden = re.findall(r'<\w+ id="([\w-]+)"[^>]* hidden>', page)

    def run(*steps: tuple) -> list[dict]:
        done = subprocess.run(
            ["node", "-e", BROWSER],
            input=json.dumps({"script": script, "hidden": hidden, "steps": steps}),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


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
    after, seconds, ending, says, left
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


def test_running_out_of_free_time_says_so_until_the_next_call(after) -> None:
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
def test_a_call_refused_at_the_start_says_there_is_no_free_time(after, seconds) -> None:
    # The disclosure is heard before the number is known.
    *_, ended = after(
        PRESS_TALK,
        ("answers", {}),
        ("sends", free(seconds)),
        ("waits", 5),
        HANG_UP,
    )

    # Not "Talk again any time", which wouldn't be true.
    assert ended == {"state": "You hung up.", "left": None, "none_left": True}


def test_a_call_juno_never_answered_says_nothing_of_free_time(after) -> None:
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
def test_without_a_number_the_page_works_as_before(after, sent) -> None:
    *_, ended = after(
        PRESS_TALK, ("answers", {}), *(("sends", each) for each in sent), HANG_UP
    )

    assert ended["state"] == "You hung up. Talk again any time."
    assert says_nothing_of_time(ended)


@pytest.mark.parametrize("used", [0, 600, 1130, 1679, 1700, 1795])
@pytest.mark.parametrize("length", [1, 61, 607])
def test_the_page_promises_what_the_next_call_is_granted(after, used, length) -> None:
    now = allowance.grant(VISITOR, used, MAX)
    length = min(length, now.seconds)  # As the agent ends it.
    *_, ended = after(
        PRESS_TALK,
        ("answers", free(now.free_left)),
        ("waits", length),
        ("disconnected", "room deleted"),
    )

    following = allowance.grant(VISITOR, used + length, MAX)
    assert ended["none_left"] == (following.seconds == 0)
    if following.seconds:
        minutes = following.free_left // 60
        assert ended["left"] == f"{minutes} minute{'' if minutes == 1 else 's'}"


def test_free_time_is_announced_once_and_links_to_the_pack(page) -> None:
    # One region that is always there. Only what is inside it is hidden.
    region = re.search(r'<div aria-live="polite">(.*?)<div id="audio">', page, re.S)[1]

    assert re.findall(r'<\w+ id="([\w-]+)" hidden>', region) == [
        "time-left",
        "no-time-left",
    ]
    assert re.findall(r'<a href="(.*?)">(.*?)</a>', region) == [
        ("/pricing", "How to get more time"),
        ("/pricing", "Get more time"),
    ]
    assert "midnight Eastern time" in region
    assert "You can call again right away." in region
