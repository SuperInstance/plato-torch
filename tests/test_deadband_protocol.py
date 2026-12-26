"""DeadbandAgent — P0 negative space, P1 safe channels, P2 optimization."""

from plato_torch.deadband_protocol import DeadbandAgent


class _NoChannels(DeadbandAgent):
    """Agent that cannot map any safe channel."""

    def map_safe_channels(self, state, negatives):
        return []


def test_act_optimizes_within_channels_when_none_are_known():
    agent = DeadbandAgent("agent")
    action = agent.act(state="state", goal="goal")
    assert action["type"] == "optimized"
    assert action["goal"] == "goal"
    assert len(agent.history) == 1


def test_act_falls_back_to_exploration_without_channels():
    agent = _NoChannels("agent")
    action = agent.act(state="state", goal="goal")
    assert action["type"] == "explore"


def test_learned_rocks_are_remembered():
    agent = DeadbandAgent("agent")
    agent.learn_negative("bad-state", "hit a wall", 0.5)
    status = agent.status()
    assert status["rocks_known"] == 1
    assert status["actions_taken"] == 0
    assert "deadband" in status["protocol"]


def test_act_records_the_chosen_action():
    agent = DeadbandAgent("agent")
    agent.act(state="state", goal="goal")
    assert agent.history[0]["state"] == "state"
    assert agent.history[0]["goal"] == "goal"
