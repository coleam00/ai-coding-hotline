"""The videos listed on the talk page, tested by running the page's own script in Node."""

import json
import re
import subprocess

import app as site
import pytest

from hotline import GOODBYE_ATTRIBUTE, SOURCES_ATTRIBUTE
from hotline.sources import Source, links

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
const { script, steps } = JSON.parse(require("fs").readFileSync(0));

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

const elements = { named: new Element("div") };
elements.named.hidden = true;
const element = (id) => (elements[id] ??= new Element(id));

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
  setTimeout: (work, wait) => (wait ? 0 : setImmediate(work)),
  clearTimeout() {},
  count: (...sent) => counted.push(sent),
});

const audio = { kind: "audio", attach: () => new Element("audio"), detach: () => [] };
const actions = {
  press: (id) => element(id).listeners.click(),
  // Juno's side joins with these attributes, or changes them.
  answers: (attributes) => {
    const agent = { isAgent: true, attributes };
    rooms.at(-1).remoteParticipants.set("agent", agent);
    rooms.at(-1).handlers.TrackSubscribed(audio, null, agent);
  },
  sends: (attributes, { room = rooms.length - 1, isAgent = true } = {}) =>
    rooms[room].handlers.ParticipantAttributesChanged({}, { isAgent, attributes }),
  drops: () => {
    rooms.at(-1).remoteParticipants.clear();
    rooms.at(-1).handlers.ParticipantDisconnected();
  },
  disconnected: (reason) => rooms.at(-1).handlers.Disconnected(reason),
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
    });
  }
  console.log(JSON.stringify(shown));
})();
"""

PRESS_TALK = ("press", "talk")


def named(*sources: Source) -> dict:
    return {SOURCES_ATTRIBUTE: links(list(sources))}


def after(*steps: tuple) -> list[dict]:
    """What the talk page shows after each step."""
    page = site.app.test_client().get("/talk").text
    scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    (script,) = [script for script in scripts if "LivekitClient" in script]
    done = subprocess.run(
        ["node", "-e", BROWSER],
        input=json.dumps({"script": script, "steps": steps}),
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
        ("sends", named(FIRST, SECOND), {"room": 0}),
    )

    assert says in ended["state"]
    assert (ended["hidden"], ended["links"]) == (False, [FIRST_LINK])
    assert (new["hidden"], new["links"]) == (True, [])
    assert (late["hidden"], late["links"]) == (True, [])


@pytest.mark.parametrize(
    "step",
    [
        ("sends", {}),  # An older agent.
        ("sends", {GOODBYE_ATTRIBUTE: "Goodbye!"}),
        ("sends", named(FIRST), {"isAgent": False}),
    ],
)
def test_nothing_is_listed_without_a_video_from_juno(step) -> None:
    shown = after(PRESS_TALK, ("answers", {}), step)[-1]

    assert (shown["hidden"], shown["links"]) == (True, [])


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
