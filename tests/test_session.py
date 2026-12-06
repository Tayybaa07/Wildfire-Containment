import pytest

from wildfire import GreedyAgent, run_episode
from wildfire.session import GameSession, build_env, wind_value


def play(session):
    while not session.done:
        session.step()
    return session


def test_game_reproduces_run_episode_with_the_same_seed():
    for seed in range(8):
        s = play(GameSession(agent="B2 Greedy", seed=seed))
        ref = run_episode(s.true_env, GreedyAgent(), seed)
        assert (s.total, s.burnt, s.turn, s.firebreaks) == (
            ref["return"], ref["burnt"], ref["steps"], ref["firebreaks"])
        assert s.saved == ref["saved"]


def test_reset_replays_the_same_game():
    s = GameSession(agent="B2 Greedy", seed=3)
    first = play(s).total
    s.reset(3)
    assert s.turn == 0 and s.total == 0.0 and not s.done
    assert play(s).total == first


def test_wrong_belief_changes_greedy_but_not_noop():
    right = GameSession(agent="B2 Greedy", true_wind="E", believed_wind="same")
    wrong = GameSession(agent="B2 Greedy", true_wind="E", believed_wind="W")
    assert not right.mismatch and wrong.mismatch
    diffs = []
    for seed in range(30):
        right.reset(seed), wrong.reset(seed)
        diffs.append(play(right).total != play(wrong).total)
    assert any(diffs)
    a = GameSession(agent="NoOp", believed_wind="same")
    b = GameSession(agent="NoOp", believed_wind="W")
    assert play(a).total == play(b).total


def test_human_player_gives_actions_and_cannot_use_step_alone():
    s = GameSession(agent="You", rows=3, cols=3, seed=1)
    assert s.agent is None
    with pytest.raises(ValueError):
        s.step()
    cell = s.state.index(0)                     # first unburnt cell
    info = s.step([cell])
    assert info["action"] == (cell,) and s.turn == 1 and s.firebreaks == 1
    with pytest.raises(ValueError):
        s.step([cell])                          # now a firebreak: illegal


def test_exact_agent_only_on_small_grids():
    with pytest.raises(ValueError):
        GameSession(agent="Exact", rows=5, cols=5)
    s = play(GameSession(agent="Exact", rows=3, cols=3, seed=0))
    assert s.done and s.total <= 0


def test_step_after_the_fire_is_out_raises():
    s = play(GameSession(agent="NoOp", seed=0))
    with pytest.raises(RuntimeError):
        s.step()


def test_grid_size_limits():
    with pytest.raises(ValueError):
        GameSession(rows=1, cols=3)
    with pytest.raises(ValueError):
        GameSession(rows=9, cols=9)


def test_build_env_wind_and_probability_scaling():
    assert wind_value("none") is None and wind_value("E") == "E"
    e = build_env(3, 3, "grass", 0, "none", p_scale=2.0)
    assert max(e.p_cell) == pytest.approx(0.95)          # capped
    assert build_env(3, 3, "grass", 0, "E").cfg.wind == "E"


def test_compare_reports_the_effect_of_a_wrong_belief():
    ok = GameSession(true_wind="E", believed_wind="same")
    rows = ok.compare(4, ["NoOp", "B2 Greedy"])
    assert [r["delta"] for r in rows] == [0.0, 0.0] and rows[0]["correct"] == rows[0]["belief"]
    bad = GameSession(true_wind="E", believed_wind="W")
    rows = bad.compare(6, ["NoOp", "B2 Greedy"])
    assert rows[0]["delta"] == 0.0 and rows[0]["agent"] == "NoOp"       # model-free: unchanged
    assert rows[1]["agent"].endswith("Greedy") and rows[1]["correct"] == ok.compare(6, ["B2 Greedy"])[0]["correct"]


def test_cell_vegetation_matches_the_map():
    assert GameSession(vegetation="grass").cell_veg == (0,) * 25
    assert GameSession(vegetation="shrub", rows=3, cols=4).cell_veg == (1,) * 12
    assert GameSession(vegetation="forest").cell_veg == (2,) * 25
    mixed = GameSession(vegetation="mixed", veg_seed=0).cell_veg
    assert len(mixed) == 25 and len(set(mixed)) == 3          # all three types appear
