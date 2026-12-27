#!/usr/bin/env python3
"""Benchmark: sentiment-biased exploration vs fixed-epsilon exploration.

PLATO's torch — pure Python, zero PyTorch dependency. This script is
stdlib-only and reproducible: every number below comes from seeded runs.

Environment: 5-arm Bernoulli bandit, arm means [0.1, 0.3, 0.5, 0.7, 0.9].
At step 600 of 1200 the means reverse ([0.9, 0.7, 0.5, 0.3, 0.1]) — the
best arm becomes the worst — so the benchmark measures both steady-state
exploitation and frustration-spike recovery after a regime change.

Agents (paired seeds, identical environment streams per replicate):
- epsilon-greedy: explore uniformly with epsilon=0.1, else pull the arm
  with the best empirical mean.
- sentiment-biased: pull via BiasedRandomness.biased_choice with weights
  = empirical mean + 0.05 (untried arms get an optimistic 0.55 weight);
  every reward is observed into RoomSentiment, which steers the choice —
  frustration boosts the known-good arm, discovery boosts untried arms.

Reported honestly, whichever way it lands: cumulative reward (total /
pre-shift / post-shift), expected regret vs the oracle arm, and recovery
time after the shift (steps until the rolling 50-step average reward
returns to >=90% of the pre-shift level; 'never' counts are shown).

Run:  PYTHONPATH=src python3 benchmarks/sentiment_vs_epsilon.py
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plato_torch.room_sentiment import BiasedRandomness, RoomSentiment

MEANS_PRE = [0.1, 0.3, 0.5, 0.7, 0.9]
MEANS_POST = list(reversed(MEANS_PRE))
STEPS = 1200
SHIFT_AT = 600
SEEDS = 30
EPSILON = 0.1


class Bandit:
    def __init__(self, rng: random.Random):
        self.rng = rng

    def pull(self, arm: int, step: int) -> float:
        mean = (MEANS_PRE if step < SHIFT_AT else MEANS_POST)[arm]
        return 1.0 if self.rng.random() < mean else 0.0

    @staticmethod
    def oracle_mean(step: int) -> float:
        return max(MEANS_PRE if step < SHIFT_AT else MEANS_POST)


class EpsilonAgent:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.counts = [0] * len(MEANS_PRE)
        self.means = [0.0] * len(MEANS_PRE)

    def choose(self) -> int:
        if self.rng.random() < EPSILON:
            return self.rng.randrange(len(MEANS_PRE))
        best = max(self.means)
        return self.rng.choice(
            [i for i, m in enumerate(self.means) if m == best])

    def observe(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]


class SentimentAgent:
    """Exploration steered by 6D room sentiment, not a fixed epsilon."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.counts = [0] * len(MEANS_PRE)
        self.means = [0.0] * len(MEANS_PRE)
        self.sentiment = RoomSentiment()
        self.biased = BiasedRandomness(self.sentiment)

    def choose(self) -> int:
        weights = [(self.means[i] + 0.05) if self.counts[i] else 0.55
                   for i in range(len(MEANS_PRE))]
        # BiasedRandomness draws from the global random module; seed it
        # from this agent's stream so replicates stay reproducible.
        random.seed(self.rng.random())
        return self.biased.biased_choice(list(range(len(MEANS_PRE))),
                                         weights)

    def observe(self, arm: int, reward: float) -> None:
        novel = self.counts[arm] == 0 or abs(reward - self.means[arm]) > 0.5
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]
        self.sentiment.observe(reward * 2 - 1, f"arm-{arm}", "bandit",
                               f"pull-{arm}", is_novel=novel)


def run(agent_cls, seed: int) -> dict:
    env = Bandit(random.Random(seed + 10_000))
    agent = agent_cls(random.Random(seed))
    rewards: list[float] = []
    regret = 0.0
    frustration_post: list[float] = []
    for step in range(STEPS):
        arm = agent.choose()
        reward = env.pull(arm, step)
        agent.observe(arm, reward)
        rewards.append(reward)
        regret += Bandit.oracle_mean(step) - reward
        if isinstance(agent, SentimentAgent) and SHIFT_AT <= step < SHIFT_AT + 50:
            frustration_post.append(agent.sentiment.read()["frustration"])
    pre_level = statistics.mean(rewards[SHIFT_AT - 100:SHIFT_AT])
    recovery = None
    for step in range(SHIFT_AT, STEPS - 50):
        if statistics.mean(rewards[step:step + 50]) >= 0.9 * pre_level:
            recovery = step - SHIFT_AT
            break
    return {
        "cum_reward": sum(rewards),
        "pre_shift": sum(rewards[:SHIFT_AT]),
        "post_shift": sum(rewards[SHIFT_AT:]),
        "regret": regret,
        "recovery_steps": recovery,
        "frustration_first50_post": (
            statistics.mean(frustration_post) if frustration_post else None),
    }


def summarize(name: str, runs: list[dict]) -> dict:
    def agg(key: str) -> tuple[float, float]:
        vals = [r[key] for r in runs]
        return statistics.mean(vals), statistics.pstdev(vals)

    recovered = [r["recovery_steps"] for r in runs
                 if r["recovery_steps"] is not None]
    summary = {
        "agent": name,
        "cum_reward_mean": round(agg("cum_reward")[0], 1),
        "cum_reward_sd": round(agg("cum_reward")[1], 1),
        "pre_shift_mean": round(agg("pre_shift")[0], 1),
        "post_shift_mean": round(agg("post_shift")[0], 1),
        "regret_mean": round(agg("regret")[0], 1),
        "recovered_runs": f"{len(recovered)}/{len(runs)}",
        "recovery_median_steps": (statistics.median(recovered)
                                  if recovered else None),
    }
    frust = [r["frustration_first50_post"] for r in runs
             if r["frustration_first50_post"] is not None]
    if frust:
        summary["frustration_first50_post_mean"] = round(
            statistics.mean(frust), 3)
    return summary


def main() -> int:
    print(f"bandit: means {MEANS_PRE} -> {MEANS_POST} at step {SHIFT_AT}, "
          f"{STEPS} steps, {SEEDS} paired seeds, epsilon={EPSILON}")
    results = {}
    for name, cls in (("epsilon-greedy", EpsilonAgent),
                      ("sentiment-biased", SentimentAgent)):
        runs = [run(cls, seed) for seed in range(SEEDS)]
        results[name] = summarize(name, runs)
        s = results[name]
        print(f"\n{name}:")
        print(f"  cumulative reward  {s['cum_reward_mean']} "
              f"+/- {s['cum_reward_sd']}")
        print(f"  pre-shift reward   {s['pre_shift_mean']}   "
              f"post-shift reward {s['post_shift_mean']}")
        print(f"  expected regret    {s['regret_mean']}")
        print(f"  recovery           {s['recovered_runs']} runs, "
              f"median {s['recovery_median_steps']} steps")
        if "frustration_first50_post_mean" in s:
            print(f"  frustration (first 50 post-shift steps, mean) "
                  f"{s['frustration_first50_post_mean']}")
    eps = results["epsilon-greedy"]["cum_reward_mean"]
    sen = results["sentiment-biased"]["cum_reward_mean"]
    verdict = ("sentiment-biased ahead" if sen > eps else
               "epsilon-greedy ahead" if eps > sen else "dead even")
    print(f"\nverdict: {verdict} by {abs(sen - eps):.1f} cumulative reward "
          f"over {STEPS} steps (means of {SEEDS} paired seeds)")
    print("json: " + json.dumps(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
