"""Packs and codes, against a real Postgres."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from hotline import allowance, purchases, record
from hotline.allowance import Grant
from hotline.callers import Caller

MAX = 600
NOON = datetime(2026, 12, 21, 17, tzinfo=timezone.utc)  # Eastern
ANN = Caller("phone:ann", "phone", "phone")
BOB = Caller("phone:bob", "phone", "phone")
NO_TIME = Grant(0)


def buy(name="one", count=False) -> str:
    """Buy a pack and return its code."""
    purchases.issue(f"cs_test_{name}", count=count)
    return purchases.find(f"cs_test_{name}").code


def start(caller=ANN, at=NOON) -> record.Call:
    call = record.Call(caller, at)
    record.start_call(call, MAX)
    return call


def redeem(code, call=None, free=NO_TIME) -> purchases.Redemption:
    return purchases.redeem(call or start(), code, free, MAX)


def paid_call(code, minutes, caller=ANN, at=NOON, free=NO_TIME) -> None:
    """A finished call that used a code. No time limit is applied to it here."""
    call = start(caller, at)
    assert redeem(code, call, free).outcome == "accepted"
    call.ended_at = at + timedelta(minutes=minutes)
    record.save_call(call)


def wrong_code(db) -> str:
    taken = {code for (code,) in db.execute("select code from purchases")}
    return next(code for code in ("000000", "000001") if code not in taken)


def test_a_checkout_reported_twice_at_once_is_one_pack_and_one_sale(db) -> None:
    with ThreadPoolExecutor() as threads:
        list(threads.map(lambda _: purchases.issue("cs_test_a", True), range(4)))
    purchases.issue("cs_test_a", True)

    assert db.execute("select count(*) from purchases").fetchone() == (1,)
    assert record.read_metrics(NOON - timedelta(days=999))["checkouts"] == 1


def test_a_code_that_is_taken_is_not_sold_again(db, monkeypatch) -> None:
    drawn = iter([7, 7, 42])
    monkeypatch.setattr(purchases.secrets, "randbelow", lambda _: next(drawn))

    assert (buy("one"), buy("two")) == ("000007", "000042")


@pytest.mark.parametrize(("free", "granted"), [(0, 600), (300, 600), (600, 600)])
def test_a_code_adds_the_pack_to_the_free_time_up_to_the_longest_call(
    db, free, granted
) -> None:
    result = redeem(buy(), free=Grant(free))

    assert result == purchases.Redemption(
        "accepted", Grant(granted, paid=True), allowance.PACK_SECONDS
    )


def test_free_time_is_used_first_and_the_pack_pays_for_the_rest(db) -> None:
    code = buy()
    paid_call(code, 8, free=Grant(5 * 60))

    assert record.start_call(record.Call(ANN, NOON), MAX) == 5 * 60
    assert redeem(code, start(BOB)).pack_seconds_left == 117 * 60


def test_a_pack_is_not_charged_for_a_call_its_free_time_covered(db) -> None:
    code = buy()
    paid_call(code, 4, free=Grant(5 * 60))

    assert record.start_call(record.Call(ANN, NOON), MAX) == 4 * 60
    assert redeem(code, start(BOB)).pack_seconds_left == 120 * 60


def test_a_hidden_callers_pack_time_is_not_taken_from_the_shared_pool(db) -> None:
    hidden = [Caller(f"withheld:{n}", "withheld", "phone") for n in range(2)]
    paid_call(buy(), 9, caller=hidden[0], free=Grant(120, withheld=True))

    assert record.start_call(record.Call(hidden[1], NOON), MAX) == 120


def test_calls_at_once_on_a_shared_code_cannot_use_more_than_the_pack(db) -> None:
    code = buy()
    db.execute("update purchases set seconds = 15 * 60")
    calls = [start(Caller(f"phone:{n}", "phone", "phone")) for n in range(4)]

    with ThreadPoolExecutor() as threads:
        results = list(threads.map(lambda call: redeem(code, call), calls))

    assert sorted((r.outcome, r.grant.seconds) for r in results) == [
        ("accepted", 5 * 60),
        ("accepted", 10 * 60),
        ("ended", 0),
        ("ended", 0),
    ]


@pytest.mark.parametrize(
    "ended", ["expires_at = now()", "seconds = 59"], ids=["expired", "used up"]
)
def test_a_pack_that_has_ended_unlocks_nothing(db, ended) -> None:
    code = buy()
    db.execute(f"update purchases set {ended}")

    free = Grant(300)
    assert redeem(code, free=free) == purchases.Redemption("ended", free)
    assert db.execute("select purchase_id from calls").fetchall() == [(None,)]
    assert db.execute("select count(*) from code_attempts").fetchone() == (0,)


def test_ending_a_pack_leaves_others_working_and_never_extends_it(db) -> None:
    refunded, other = buy("one"), buy("two")
    purchases.end("cs_test_one", count=False)
    ended_at = purchases.find("cs_test_one").expires_at
    purchases.end("cs_test_one", count=False)

    assert purchases.find("cs_test_one").expires_at == ended_at
    assert redeem(refunded).outcome == "ended"
    assert redeem(other).outcome == "accepted"


def test_all_packs_share_a_daily_ceiling_and_work_again_the_next_day(db) -> None:
    for n in range(30):
        paid_call(buy(str(n)), 10)
    code = buy("last")

    assert redeem(code, start(BOB)).outcome == "busy"
    tomorrow = start(BOB, NOON + timedelta(days=1))
    assert redeem(code, tomorrow).outcome == "accepted"


def test_one_caller_gets_five_wrong_tries_a_day(db) -> None:
    code = buy()
    free = Grant(300)
    wrong = wrong_code(db)
    for _ in range(5):
        assert redeem(wrong, free=free) == purchases.Redemption("wrong", free)

    # Even the right code, or the answer would tell a guesser something.
    assert redeem(code, free=free) == purchases.Redemption("locked", free)
    assert redeem(code, start(BOB)).outcome == "accepted"

    db.execute("update code_attempts set attempted_at = now() - interval '1 day'")
    assert redeem(code).outcome == "accepted"


def test_everyone_together_gets_twenty_wrong_tries_an_hour(db) -> None:
    code = buy()
    wrong = wrong_code(db)
    for n in range(20):
        caller = Caller(f"phone:{n}", "phone", "phone")
        assert redeem(wrong, start(caller)).outcome == "wrong"
    assert redeem(code).outcome == "paused"

    db.execute("update code_attempts set attempted_at = now() - interval '1 hour'")
    assert redeem(code).outcome == "accepted"


def test_hidden_numbers_share_their_tries(db) -> None:
    code = buy()
    for n in range(5):
        redeem(wrong_code(db), start(Caller(f"withheld:{n}", "withheld", "phone")))

    another = start(Caller("withheld:x", "withheld", "phone"))
    assert redeem(code, another).outcome == "locked"


def test_a_code_works_on_a_call_the_record_missed_the_start_of(db) -> None:
    unsaved = record.Call(ANN, NOON)

    assert redeem(buy(), unsaved).outcome == "accepted"
    assert db.execute("select id, free_seconds from calls").fetchall() == [
        (unsaved.id, 0)
    ]
