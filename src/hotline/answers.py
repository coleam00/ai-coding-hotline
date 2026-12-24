"""The questions the site answers in writing, and the video moments behind each answer.

Only the site uses this. The home page's list, the answer pages, the sitemap and
tests/test_answers.py all read it, so adding an Answer here adds its page.
"""

from dataclasses import dataclass
from functools import partial

from hotline.sources import Source


@dataclass(frozen=True)
class Point:
    """One part of an answer, and the moment that supports all of it."""

    heading: str
    text: str
    source: Source


@dataclass(frozen=True)
class Answer:
    slug: str
    question: str
    description: str  # What a search result shows under the title.
    short: str  # Says nothing that the points don't.
    points: tuple[Point, ...]


GUIDE = partial(
    Source,
    "Tliio-33w4g",
    "The Ultimate Guide to Making Your Entire Development Cycle AI Native",
)
SKILLS = partial(
    Source,
    "MbiMwgbGdxw",
    "Every Claude Code Skill I Use to Drive My Entire Development Process",
)
FIXES = partial(
    Source,
    "UbylWXukvR8",
    "11 Tiny Coding Agent Fixes With A Stupid Amount Of Payoff",
)
MORE_FIXES = partial(
    Source,
    "hMEQ4rdaOLw",
    "11 More Tiny Coding Agent Fixes With A Stupid Amount Of Payoff (Learn These Now)",
)
WORKFLOW = partial(
    Source,
    "goOZSXmrYQ4",
    "My COMPLETE Agentic Coding Workflow to Build Anything (No Fluff or Overengineering)",
)
HOOKS = partial(
    Source,
    "msfMqW92Y8Q",
    "Watch This If Your Coding Agent is Ignoring Your Rules (You Need Hooks)",
)
FACTORIES = partial(
    Source, "r5iPi8RL7A8", "5 Types of AI Software Factories Clearly Explained"
)

# In the home page's order. The rules for what goes in here:
# - The questions are ours, never one a caller asked.
# - Read the moment first. It must support its whole point.
# - Paraphrase, and say whose view it is. If a guest is speaking, name the guest.
# - Never write as Cole, or as if Cole wrote it.
ANSWERS = {
    answer.slug: answer
    for answer in (
        Answer(
            slug="plan-a-feature",
            question="How do I plan a feature before I hand it to a coding agent?",
            description=(
                "Talk the feature through with the agent, write a plan that says how it "
                "will be tested, then build it in a new conversation. With links to the "
                "video moments."
            ),
            short=(
                "Talk it through with the agent first. Turn that conversation into a "
                "written plan that says how the work will be tested, and read it "
                "yourself. Then give the plan to a new conversation to build."
            ),
            points=(
                Point(
                    "Talk before you plan",
                    "For anything bigger than a very small ticket, Cole suggests 20 to 30 "
                    "minutes of conversation with the agent before it writes a "
                    "structured plan.",
                    GUIDE(4621),
                ),
                Point(
                    "Ask about what you don't understand",
                    "If you can't answer one of the agent's questions, ask it to explain "
                    "the options and their pros and cons. Cole says you and the agent "
                    "should both be confident about what you're building before it "
                    "writes any code.",
                    GUIDE(4527),
                ),
                Point(
                    "Give every plan the same parts",
                    "Cole's plans hold a description of the feature, a user story, the "
                    "problem it solves, the files and outside documentation the agent "
                    "should read, and a list of tasks.",
                    GUIDE(4712),
                ),
                Point(
                    "Decide how it will be tested",
                    "Cole calls the testing strategy the most important part of the "
                    "plan. He has the agent write it before any code: the tests, the "
                    "edge cases and the exact commands to run.",
                    SKILLS(955),
                ),
                Point(
                    "Read the plan yourself",
                    "The whole plan is worth checking, but Cole says you can put most of "
                    "your attention on the testing strategy and on whether the agent "
                    "understands what you want.",
                    SKILLS(1120),
                ),
                Point(
                    "Build in a new conversation",
                    "The planning conversation is probably long by now, and too much "
                    "context makes a model worse. Cole starts a new one and gives it "
                    "only the plan.",
                    SKILLS(1152),
                ),
            ),
        ),
        Answer(
            slug="claude-code-instructions-file",
            question="What belongs in the instructions file Claude Code reads?",
            description=(
                "What to put in CLAUDE.md, what to leave out, how long to make it, and "
                "what fits better in another file or a hook. With links to the video "
                "moments."
            ),
            short=(
                "That file is CLAUDE.md. Put in only what is specific to your project "
                "and true for every task. Keep it short, and move the rest to files the "
                "agent reads when it needs them."
            ),
            points=(
                Point(
                    "Keep your project's own rules",
                    "Cole keeps it to the constraints and conventions of your project "
                    "that apply whatever the agent is working on.",
                    FIXES(575),
                ),
                Point(
                    "Leave out general advice",
                    "Models used to need the basics explained, such as how to write a "
                    "pull request or why not to repeat yourself. Cole says lines like "
                    "those now do more harm than good.",
                    FIXES(543),
                ),
                Point(
                    "Aim for a few hundred lines at most",
                    "Cole gives Anthropic's recommendation as under 200 lines, and "
                    "usually says under 300 himself. He adds that there is no set "
                    "number. The point is to avoid files of 1,000 lines.",
                    FIXES(562),
                ),
                Point(
                    "Put the details in other files",
                    "Name each file and say when to read it. Cole's example has one for "
                    "front-end components and one for API routes, so only CLAUDE.md is "
                    "loaded from the start.",
                    WORKFLOW(1167),
                ),
                Point(
                    "Use a hook for what must always happen",
                    "Agents sometimes skip part of a rule such as running all the tests. "
                    "Cole's fix is a hook that runs them every time the agent finishes, "
                    "and sends it back to work if any fail.",
                    HOOKS(181),
                ),
                Point(
                    "Prune it",
                    "The more bloated the file, the more the agent is likely to miss. "
                    "Cole says newer models no longer need much of what used to go in "
                    "it, and suggests cutting it back from time to time.",
                    MORE_FIXES(764),
                ),
            ),
        ),
        Answer(
            slug="check-agent-written-code",
            question="How can I check code an agent wrote without reading every line?",
            description=(
                "Have the agent prove its work, have a new conversation review it, and "
                "try the result yourself. What that saves you, and what it doesn't. "
                "With links to the video moments."
            ),
            short=(
                "Have the agent prove its work, have a separate conversation review it, "
                "and try the result yourself. That makes your review faster but doesn't "
                "replace it: Cole still suggests a quick look through the code if you "
                "are technical."
            ),
            points=(
                Point(
                    "Plan the tests before the code",
                    "The agent can then run them and fix its own mistakes, so what you "
                    "get back is never its first attempt. Cole says he has to step in "
                    "much less this way.",
                    SKILLS(1014),
                ),
                Point(
                    "Ask for evidence",
                    "Cole doesn't settle for being told that the tests pass. He wants "
                    "the real commands with their output, and screenshots of the app. "
                    "He says it lets him review faster and with more confidence.",
                    MORE_FIXES(300),
                ),
                Point(
                    "Have it use the app as a person would",
                    "That means clicking the buttons and typing into the forms with a "
                    "browser tool. Cole says agents write plenty of unit and integration "
                    "tests, but those aren't enough by themselves.",
                    MORE_FIXES(417),
                ),
                Point(
                    "Never let the writer approve its own work",
                    "An agent can't see its own assumptions, so Cole always has a new "
                    "conversation do the review. Tell it what was built, or point it at "
                    "the pull request or the uncommitted changes.",
                    FIXES(865),
                ),
                Point(
                    "Ask what is wrong with it",
                    "When the agent hands work back, ask what would stop it from working "
                    "and what is missing compared with what you asked for. Cole says to "
                    "expect a long list, and that usually a couple of things on it "
                    "matter.",
                    MORE_FIXES(137),
                ),
                Point(
                    "Do the last check yourself",
                    "Before you open the pull request, Cole says to go through the app "
                    "by hand. If you are technical, he says you should probably do a "
                    "quick code review too.",
                    GUIDE(5174),
                ),
            ),
        ),
        Answer(
            slug="ai-software-factory",
            question="What is an AI software factory, and where would I start?",
            description=(
                "What an AI software factory is, how one works, and why to start with "
                "one where you review every pull request. With links to the video "
                "moments."
            ),
            short=(
                "It is a system that lets coding agents work through a batch of issues "
                "by themselves, while you plan at the start and check at the end. Start "
                "with one where you review every pull request."
            ),
            points=(
                Point(
                    "What it is",
                    "Cole describes it as most often giving a coding agent the autonomy "
                    "to handle a group of issues in one batch. You stay closely involved "
                    "in planning them and in checking the result.",
                    FACTORIES(94),
                ),
                Point(
                    "What it isn't",
                    "A factory that plans, builds and ships to production with no human "
                    "review is what Cole calls a dark factory. He doesn't think we will "
                    "ever get there, because nobody describes what they want perfectly "
                    "every time.",
                    FACTORIES(182),
                ),
                Point(
                    "How one works",
                    "In Cole's own factory, a planning document is split into issues. "
                    "Each issue is then planned, built and checked, with a separate "
                    "agent session for each step.",
                    FACTORIES(832),
                ),
                Point(
                    "Where to start",
                    "Start with what Cole calls a PR factory, where you review every "
                    "pull request. He says it is the easiest way in, because you can "
                    "test the core build loop before you try anything bigger.",
                    FACTORIES(700),
                ),
                Point(
                    "Where to go next",
                    "Cole's main recommendation is the release factory. You plan a set "
                    "of tickets with your agent, and the factory builds them as one "
                    "batch. He says it has the best balance of autonomy and control.",
                    FACTORIES(728),
                ),
                Point(
                    "What you check at the end of a batch",
                    "The finished work is merged together and put on a staging site. "
                    "Cole reviews that one combined pull request and tests staging "
                    "himself.",
                    FACTORIES(885),
                ),
            ),
        ),
    )
}
