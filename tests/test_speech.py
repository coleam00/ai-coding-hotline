import pytest

from speech import speak_commands, spoken


@pytest.mark.parametrize(
    ("command", "said"),
    [
        # one-letter flags
        ("git checkout -b new-name", "git checkout dash b new dash name"),
        ("git switch -c new-name", "git switch dash c new dash name"),
        ("git branch -d old", "git branch dash d old"),
        ("git branch -D old", "git branch dash capital D old"),
        ("git branch -m new", "git branch dash m new"),
        ('git commit -m "message"', "git commit dash m quote message quote"),
        ('git commit -am "message"', "git commit dash a m quote message quote"),
        ("git push -u origin new", "git push dash u origin new"),
        ("git stash -u", "git stash dash u"),
        ("git clean -fd", "git clean dash f d"),
        ("python -m venv .venv", "python dash m venv dot venv"),
        (
            "pip install -r requirements.txt",
            "pip install dash r requirements dot txt",
        ),
        ("npm install -D vite", "npm install dash capital D vite"),
        ("npm init -y", "npm init dash y"),
        ("docker build -t app .", "docker build dash t app dot"),
        ("docker run -p 3000:3000 app", "docker run dash p 3000 colon 3000 app"),
        ("docker compose up -d", "docker compose up dash d"),
        ("cp -r old new", "cp dash r old new"),
        ("ls -a", "ls dash a"),
        ("mkdir -p one/two", "mkdir dash p one slash two"),
        ("tar -xzf a.tar.gz", "tar dash x z f a dot tar dot gz"),
        ('grep -r "word" .', "grep dash r quote word quote dot"),
        ("ssh-keygen -t ed25519", "ssh dash keygen dash t ed25519"),
        (
            "curl -O https://a.com/b.txt",
            "curl dash capital O https colon slash slash a dot com slash b dot txt",
        ),
        # word flags, and every dash inside them
        ("git reset --soft HEAD~1", "git reset dash dash soft HEAD tilde 1"),
        ("git reset --hard HEAD^", "git reset dash dash hard HEAD caret"),
        ("pip install --upgrade ruff", "pip install dash dash upgrade ruff"),
        (
            "git push --force-with-lease",
            "git push dash dash force dash with dash lease",
        ),
        (
            "git commit --amend --no-edit",
            "git commit dash dash amend dash dash no dash edit",
        ),
        ("git rm --cached a.txt", "git rm dash dash cached a dot txt"),
        ("npm install --save-dev vite", "npm install dash dash save dash dev vite"),
        ("git log --oneline", "git log dash dash oneline"),
        ("git log --graph", "git log dash dash graph"),
        ("docker build --no-cache .", "docker build dash dash no dash cache dot"),
        ("git diff --name-only", "git diff dash dash name dash only"),
        ("git diff --staged", "git diff dash dash staged"),
        ("git merge --no-commit new", "git merge dash dash no dash commit new"),
        (
            "pip install --no-cache-dir ruff",
            "pip install dash dash no dash cache dash dir ruff",
        ),
        ("git clone --depth 1 [url]", "git clone dash dash depth 1 url"),
        ("git fetch --prune", "git fetch dash dash prune"),
        ("pip list --outdated", "pip list dash dash outdated"),
        ("git push --tags", "git push dash dash tags"),
        ("git pull --ff-only", "git pull dash dash ff dash only"),
        (
            "git branch --set-upstream-to=origin/main",
            "git branch dash dash set dash upstream dash to equals origin slash main",
        ),
        ("git rebase --continue", "git rebase dash dash continue"),
        ("git restore .", "git restore dot"),
        ("git checkout -- .", "git checkout dash dash dot"),
        # everything else
        ("chmod +x run_me.sh", "chmod plus x run underscore me dot sh"),
        ("git branch -D <old name>", "git branch dash capital D old name"),
        (
            "pip install uvicorn[standard]",
            "pip install uvicorn open bracket standard close bracket",
        ),
        (".github/workflows", "dot github slash workflows"),
        ("git add . && git status", "git add dot ampersand ampersand git status"),
    ],
)
def test_a_command_is_said_so_that_it_can_be_typed(command: str, said: str) -> None:
    assert spoken(command) == said


async def heard(*chunks: str) -> list[str]:
    async def reply():
        for chunk in chunks:
            yield chunk

    return [said async for said in speak_commands(reply())]


REPLY = (
    '<expr type="expression" label="calm-ish"/> Use `git stash -u`. It\'s safe, e.g. '
    'for <expr type="prosody" label="emphasis">new</expr> files. Then `git status`?'
)
SAID = (
    '<expr type="expression" label="calm-ish"/> Use git stash dash u. It\'s safe, e.g. '
    'for <expr type="prosody" label="emphasis">new</expr> files. Then git status?'
)


@pytest.mark.parametrize("size", [1, 3, 7, len(REPLY)])
async def test_only_commands_change_however_the_reply_is_split(size: int) -> None:
    chunks = [REPLY[i : i + size] for i in range(0, len(REPLY), size)]
    assert "".join(await heard(*chunks)) == SAID


async def test_words_are_passed_on_as_they_arrive() -> None:
    assert await heard("Sure. ", "Run `git ", "stash`", " now.") == [
        "Sure. ",
        "Run ",
        "git stash",
        " now.",
    ]


async def test_a_command_that_never_ends_is_left_as_it_was_written() -> None:
    assert await heard("Run `git stash. It's safe") == ["Run ", "git stash. It's safe"]
