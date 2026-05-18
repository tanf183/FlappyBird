#!/usr/bin/env python
"""Train or run a lightweight reinforcement-learning Flappy Bird agent.

This agent uses tabular Q-learning over compact game-state features exposed by
``game/wrapped_flappy_bird.py``. It is intentionally dependency-light so the
project can train an RL bird without the obsolete TensorFlow 0.x stack.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


ACTIONS = 2
DEFAULT_MODEL = Path("saved_networks/q_learning_bird.pkl")


def configure_headless(render: bool) -> None:
    if not render:
        os.environ["FLAPPY_RENDER"] = "0"
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    else:
        os.environ.pop("FLAPPY_RENDER", None)
        if os.environ.get("SDL_VIDEODRIVER") == "dummy":
            os.environ.pop("SDL_VIDEODRIVER")
        if os.environ.get("SDL_AUDIODRIVER") == "dummy":
            os.environ.pop("SDL_AUDIODRIVER")


def load_game():
    sys.path.append("game")
    import wrapped_flappy_bird as game

    return game


def new_q_table():
    return defaultdict(lambda: np.zeros(ACTIONS, dtype=np.float32))


def load_q_table(path: Path):
    if not path.exists():
        return new_q_table()

    with path.open("rb") as f:
        raw_table = pickle.load(f)

    table = new_q_table()
    for state, values in raw_table.items():
        table[state] = np.array(values, dtype=np.float32)
    return table


def save_q_table(q_table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {state: values.tolist() for state, values in q_table.items()}
    with path.open("wb") as f:
        pickle.dump(serializable, f)


def choose_action(q_table, state, epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randrange(ACTIONS)
    return int(np.argmax(q_table[state]))


def train(args) -> None:
    configure_headless(args.render)
    game = load_game()
    env = game.GameState(render=args.render, fps=args.fps)
    q_table = load_q_table(args.model)

    epsilon = args.epsilon
    best_score = 0

    for episode in range(1, args.episodes + 1):
        env.reset()
        state = env.get_discrete_state()
        total_reward = 0.0
        score = 0

        for _step in range(args.max_steps):
            action = choose_action(q_table, state, epsilon)
            _next_obs, reward, done, info = env.step(action)
            next_state = env.get_discrete_state()

            best_next = float(np.max(q_table[next_state]))
            td_target = reward + (0.0 if done else args.gamma * best_next)
            td_error = td_target - q_table[state][action]
            q_table[state][action] += args.alpha * td_error

            state = next_state
            total_reward += reward
            score = info["score"]

            if done:
                break

        epsilon = max(args.min_epsilon, epsilon * args.epsilon_decay)
        best_score = max(best_score, score)

        if episode % args.log_every == 0:
            print(
                f"episode={episode} score={score} best={best_score} "
                f"reward={total_reward:.1f} epsilon={epsilon:.3f} "
                f"states={len(q_table)}"
            )

        if episode % args.save_every == 0:
            save_q_table(q_table, args.model)

    save_q_table(q_table, args.model)
    print(f"saved Q-table to {args.model}")


def play(args) -> None:
    configure_headless(True)
    game = load_game()
    env = game.GameState(render=True, fps=args.fps)
    q_table = load_q_table(args.model)

    for episode in range(1, args.episodes + 1):
        env.reset()
        state = env.get_discrete_state()
        score = 0

        for _step in range(args.max_steps):
            action = int(np.argmax(q_table[state]))
            _next_obs, _reward, done, info = env.step(action)
            state = env.get_discrete_state()
            score = info["score"]
            if done:
                break

        print(f"episode={episode} score={score}")
        if args.episode_gap > 0:
            time.sleep(args.episode_gap)

    if args.hold_seconds > 0:
        print(f"playback finished, keeping window open for {args.hold_seconds:.1f}s")
        time.sleep(args.hold_seconds)


def parse_args():
    parser = argparse.ArgumentParser(description="Q-learning Flappy Bird agent")
    parser.add_argument("--mode", choices=("train", "play"), default="train")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=0.35)
    parser.add_argument("--min-epsilon", type=float, default=0.02)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--render", action="store_true", help="show the game while training")
    parser.add_argument("--episode-gap", type=float, default=0.7, help="pause between rendered play episodes")
    parser.add_argument("--hold-seconds", type=float, default=5.0, help="keep the play window open after playback")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        play(args)


if __name__ == "__main__":
    main()
