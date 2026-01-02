"""
Next Station: Tokyo - Main Runner
"""

import argparse
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from algorithms import PPOAgent, PPOAgentParallel, SelfPlayTrainer
from environments.next_station_tokyo import (
    Card,
    CardType,
    GameState,
    GameVisualizer,
    SharedObjective,
    Symbol,
    TokyoEnvironment,
    VectorizedTokyoEnv,
)


def train(episodes: int = 2000, save_dir: str = "checkpoints", use_objectives: bool = True):
    os.makedirs(save_dir, exist_ok=True)
    env = TokyoEnvironment(use_objectives=use_objectives)
    agent = PPOAgent(TokyoEnvironment.STATE_SIZE, TokyoEnvironment.MAX_ACTIONS)
    env.map.print_grid()
    history = []
    best = float('-inf')

    obj_str = "random 2/episode" if use_objectives else "disabled"
    print(f"\nTraining on {agent.device} for {episodes} episodes (objectives: {obj_str})")
    print(f"Network: {sum(p.numel() for p in agent.net.parameters()):,} parameters")

    for ep in range(episodes):
        s = env.reset()
        m = env.get_action_mask()
        while True:
            a, lp, v = agent.act(s, m)
            ns, r, done, info = env.step(a)
            nm = env.get_action_mask()
            agent.store(s, a, r, done, v, lp, m)
            s, m = ns, nm
            if done:
                break

        agent.update(s, m)
        score = info.get("final_score", 0)
        history.append(score)

        if score > best:
            best = score
            agent.save(f"{save_dir}/best.pt", ep, best, history)

        if (ep + 1) % 25 == 0:
            avg = np.mean(history[-50:]) if len(history) >= 50 else np.mean(history)
            lr = agent.opt.param_groups[0]['lr']
            print(f"Ep {ep+1:4d} | Avg: {avg:.1f} | Best: {best:.0f} | Last: {score:.0f} | LR: {lr:.1e}")

        if (ep + 1) % 100 == 0:
            stats = info.get("stats", {})
            scores_info = info.get("scores", {})
            print(f"         Moves: {stats.get('total_moves', 0)} | Passes: {stats.get('total_passes', 0)}")
            if scores_info.get('objectives_completed'):
                print(f"         Objectives: {scores_info['objectives_completed']}")

        agent.save(f"{save_dir}/latest.pt", ep, best, history)

    print(f"\nTraining complete! Best: {best}")
    return agent, history


def train_parallel(
    n_updates: int = 500,
    n_envs: int = 16,
    steps_per_update: int = 256,
    save_dir: str = "checkpoints",
    use_objectives: bool = True,
):
    os.makedirs(save_dir, exist_ok=True)

    env = VectorizedTokyoEnv(n_envs=n_envs, use_objectives=use_objectives)
    agent = PPOAgentParallel(
        TokyoEnvironment.STATE_SIZE,
        TokyoEnvironment.MAX_ACTIONS,
        n_envs=n_envs,
    )

    env.envs[0].map.print_grid()

    obj_str = "random 2/episode" if use_objectives else "disabled"
    print(f"\nParallel training on {agent.device}")
    print(f"  Environments: {n_envs}")
    print(f"  Steps/update: {steps_per_update}")
    print(f"  Total updates: {n_updates}")
    print(f"  Objectives: {obj_str}")
    print(f"  Effective batch: {n_envs * steps_per_update} steps/update")
    print(f"  Network: {sum(p.numel() for p in agent.net.parameters()):,} parameters")

    history = []
    best = float('-inf')
    total_episodes = 0

    states, masks = env.reset()

    for update in range(n_updates):
        rollout = {
            "states": [],
            "actions": [],
            "rewards": [],
            "dones": [],
            "values": [],
            "log_probs": [],
            "masks": [],
        }

        for _ in range(steps_per_update):
            actions, log_probs, values = agent.act_batch(states, masks)
            next_states, next_masks, rewards, dones, infos = env.step(actions)

            for i in range(n_envs):
                rollout["states"].append(states[i])
                rollout["actions"].append(actions[i])
                rollout["rewards"].append(rewards[i])
                rollout["dones"].append(dones[i])
                rollout["values"].append(values[i])
                rollout["log_probs"].append(log_probs[i])
                rollout["masks"].append(masks[i])

            states, masks = next_states, next_masks

        _, _, next_values = agent.act_batch(states, masks)

        all_advantages = []
        all_returns = []

        for i in range(n_envs):
            env_indices = list(range(i, len(rollout["rewards"]), n_envs))
            env_rewards = [rollout["rewards"][j] for j in env_indices]
            env_values = [rollout["values"][j] for j in env_indices]
            env_dones = [rollout["dones"][j] for j in env_indices]

            adv, ret = agent.compute_gae(env_rewards, env_values, env_dones, next_values[i])
            all_advantages.append(adv)
            all_returns.append(ret)

        final_advantages = np.zeros(len(rollout["rewards"]), dtype=np.float32)
        final_returns = np.zeros(len(rollout["rewards"]), dtype=np.float32)

        for i in range(n_envs):
            env_indices = list(range(i, len(rollout["rewards"]), n_envs))
            for j, idx in enumerate(env_indices):
                final_advantages[idx] = all_advantages[i][j]
                final_returns[idx] = all_returns[i][j]

        rollout["states"] = np.array(rollout["states"])
        rollout["actions"] = np.array(rollout["actions"])
        rollout["masks"] = np.array(rollout["masks"])
        rollout["log_probs"] = np.array(rollout["log_probs"])
        rollout["advantages"] = final_advantages
        rollout["returns"] = final_returns

        agent.update(rollout)

        completed = env.get_completed_episodes()
        for ep in completed:
            history.append(ep["final_score"])
            total_episodes += 1
            if ep["final_score"] > best:
                best = ep["final_score"]
                agent.save(f"{save_dir}/best.pt", update, best, history)

        if (update + 1) % 10 == 0:
            recent = history[-100:] if len(history) >= 100 else history
            avg = np.mean(recent) if recent else 0
            lr = agent.opt.param_groups[0]['lr']
            print(
                f"Update {update+1:4d} | Episodes: {total_episodes:5d} | "
                f"Avg: {avg:.1f} | Best: {best:.0f} | LR: {lr:.1e}"
            )

        if (update + 1) % 50 == 0:
            agent.save(f"{save_dir}/latest.pt", update, best, history)
            if completed:
                last = completed[-1]
                stats = last.get("stats", {})
                scores = last.get("scores", {})
                print(
                    f"         Last game: {last['final_score']:.0f} pts | "
                    f"Moves: {stats.get('total_moves', 0)} | "
                    f"Passes: {stats.get('total_passes', 0)}"
                )
                if scores.get('objectives_completed'):
                    print(f"         Objectives: {scores['objectives_completed']}")

    agent.save(f"{save_dir}/final.pt", n_updates, best, history)
    print(f"\nTraining complete! Best: {best:.0f} | Total episodes: {total_episodes}")
    return agent, history


def train_self_play(
    n_updates: int = 1000,
    n_envs: int = 8,
    steps_per_update: int = 256,
    save_dir: str = "checkpoints_selfplay",
    use_objectives: bool = True,
):
    """Train using self-play with ELO tracking."""
    trainer = SelfPlayTrainer(
        state_size=TokyoEnvironment.STATE_SIZE,
        action_size=TokyoEnvironment.MAX_ACTIONS,
        n_envs=n_envs,
        save_dir=save_dir,
    )

    trainer.train(
        n_updates=n_updates,
        steps_per_update=steps_per_update,
        use_objectives=use_objectives,
    )

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(trainer.elo.history)
    plt.xlabel("Games")
    plt.ylabel("ELO")
    plt.title("ELO Rating Over Time")

    plt.subplot(1, 2, 2)
    if trainer.stats["margin_history"]:
        margins = trainer.stats["margin_history"]
        window = min(100, len(margins))
        if len(margins) > window:
            ma = np.convolve(margins, np.ones(window) / window, mode='valid')
            plt.plot(range(window - 1, len(margins)), ma)
        else:
            plt.plot(margins)
    plt.xlabel("Games")
    plt.ylabel("Score Margin")
    plt.title("Win Margin Over Time")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_selfplay.png"), dpi=150)
    print(f"Training plot saved to {save_dir}/training_selfplay.png")

    return trainer


def play_visualized(agent: PPOAgent, output_dir: str = "game_output", use_objectives: bool = True):
    os.makedirs(output_dir, exist_ok=True)
    env = TokyoEnvironment(use_objectives=use_objectives)
    viz = GameVisualizer(env.map)
    s = env.reset()
    m = env.get_action_mask()
    step = 0

    if env.state.active_objectives:
        print(f"Active objectives: {[obj.name for obj in env.state.active_objectives]}")

    while True:
        color = GameState.LINE_COLORS[env.state.current_round]
        title = f"Step {step} | Round {env.state.current_round + 1} | {color.upper()}"
        viz.draw(env.state, title, f"{output_dir}/step_{step:03d}.png", env.current_card)
        a, _, _ = agent.act(s, m, deterministic=True)
        ns, _, done, info = env.step(a)
        nm = env.get_action_mask()
        s, m = ns, nm
        step += 1
        if done:
            viz.draw(env.state, f"FINAL: {info['final_score']} pts", f"{output_dir}/final.png")
            print(f"Game saved to {output_dir}/")
            if "stats" in info:
                stats = info["stats"]
                print(f"\nMoves: {stats['total_moves']} | Passes: {stats['total_passes']}")
                print(f"Stations: {stats['total_stations']} | Districts: {stats['total_districts']}")
                if info["scores"].get("objectives_completed"):
                    print(f"Objectives: {info['scores']['objectives_completed']}")
            return info


def play_interactive(model_path: str):
    env = TokyoEnvironment(use_objectives=False)
    viz = GameVisualizer(env.map)
    agent = PPOAgent(TokyoEnvironment.STATE_SIZE, TokyoEnvironment.MAX_ACTIONS)

    if model_path:
        try:
            ckpt = agent.load(model_path)
            print(f"Loaded model from episode {ckpt.get('episode', ckpt.get('update', 'unknown'))} "
                  f"with best score {ckpt.get('best', ckpt.get('elo', 'unknown'))}")
        except FileNotFoundError:
            print(f"Model not found at {model_path} - agent will act randomly!")
    else:
        print("No model specified - agent will act randomly!")

    print("\n" + "=" * 60)
    print("NEXT STATION: TOKYO - Interactive Mode")
    print("=" * 60)

    print("\nShared Objectives (select 0, 1, or 2):")
    print("  1. 4+ Tourist Stamps")
    print("  2. 4+ Line Interchange")
    print("  3. All Loop Stations")
    print("  4. All 13 Districts")
    print("  5. All Central Stations")
    print("  Enter numbers separated by space, or press Enter for none:")

    selected_objectives: list[SharedObjective] = []
    while True:
        obj_input = input("Select objectives: ").strip()
        if not obj_input:
            break
        try:
            nums = [int(x) for x in obj_input.split()]
            if all(1 <= n <= 5 for n in nums) and len(nums) <= 2:
                selected_objectives = [list(SharedObjective)[n - 1] for n in nums]
                break
            print("Enter 0-2 numbers between 1 and 5")
        except ValueError:
            print("Invalid input")

    if selected_objectives:
        print(f"Active objectives: {[obj.name for obj in selected_objectives]}")
    else:
        print("No objectives active")

    print("\n" + "-" * 60)
    print("Card input: c, t, s, p, j, x (prefix 'p' for pink, e.g., 'pc')")
    print("Commands: q=quit, v=board, g=grid, o=objectives, h=help")
    print("=" * 60)

    env.map.print_grid()

    env.state = GameState(env.map, selected_objectives)
    env.state.start_round(0)
    env._reset_stats()
    env.current_card = None

    def parse_card(input_str: str) -> Optional[Card]:
        s = input_str.strip().lower()
        if not s:
            return None
        is_pink = s.startswith('p') and len(s) > 1
        if is_pink:
            s = s[1:]
        symbol_map = {
            'c': Symbol.CIRCLE,
            't': Symbol.TRIANGLE,
            's': Symbol.SQUARE,
            'p': Symbol.PENTAGON,
        }
        if s == 'j':
            return Card(CardType.JOKER, None, is_pink)
        elif s == 'x':
            return Card(CardType.SPLIT, None, is_pink)
        elif s in symbol_map:
            return Card(CardType.SYMBOL, symbol_map[s], is_pink)
        return None

    def describe_station(sid: int) -> str:
        st = env.map.stations[sid]
        loop_str = " [LOOP]" if st.on_central_loop else ""
        return f"Station {sid}: {st.symbol.name} at ({st.row},{st.col}){loop_str}"

    def show_board():
        color = GameState.LINE_COLORS[env.state.current_round]
        title = f"Round {env.state.current_round + 1} | {color.upper()}"
        viz.draw(env.state, title, current_card=env.current_card)
        plt.show()

    def show_objectives():
        if not env.state.active_objectives:
            print("\nNo objectives active")
            return
        print("\nObjectives Status:")
        for obj in env.state.active_objectives:
            status = "✓" if env.state.check_objective(obj) else "✗"
            print(f"  {status} {obj.name}")

    input("\nPress Enter to start...")

    while True:
        color = GameState.LINE_COLORS[env.state.current_round]
        print(f"\n{'=' * 60}")
        print(f"ROUND {env.state.current_round + 1}/4 - {color.upper()} LINE")
        print(f"Turn {env.state.turn_in_round + 1} | Subway: {env.state.subway_count}/5")
        if env.state.split_mode:
            print(">> SPLIT ACTIVE - Can branch from any station <<")
        if env.state.current_line and env.state.current_line.stations:
            if env.state.split_mode:
                print(f"Available starts: {len(env.state.current_line.stations)} stations")
            else:
                endpoints = env.state.current_line.get_endpoints()
                print(f"Endpoints: {[describe_station(e) for e in endpoints]}")
        print("=" * 60)

        while True:
            user_input = input("\nEnter card (or q/v/g/o/h): ").strip().lower()
            if user_input == 'q':
                scores = env.state.calculate_final_score()
                print(f"\nFinal: {scores['final']}")
                return
            elif user_input == 'v':
                show_board()
                continue
            elif user_input == 'g':
                env.map.print_grid()
                continue
            elif user_input == 'o':
                show_objectives()
                continue
            elif user_input == 'h':
                print("Cards: c t s p j x (prefix 'p' for pink)")
                continue
            card = parse_card(user_input)
            if card:
                break
            print("Invalid. Try: c, t, s, p, j, x")

        env.current_card = card
        env.state.turn_in_round += 1
        if not card.is_pink:
            env.state.subway_count += 1

        card_name = ("PINK " if card.is_pink else "") + (
            "JOKER" if card.card_type == CardType.JOKER else
            "SPLIT" if card.card_type == CardType.SPLIT else
            card.symbol.name if card.symbol else ""
        )
        print(f"\nCard: {card_name}")

        if card.card_type == CardType.SPLIT:
            if env.state.turn_in_round > 2:
                env.state.split_mode = True
                env.episode_stats["splits_used"] += 1
                print("Split activated! Can branch from any station on your line.")
            else:
                print("Split ignored (turn 1-2)")

            while True:
                user_input = input("Follow-up card: ").strip().lower()
                if user_input in ('q', 'v', 'g', 'o'):
                    continue
                card = parse_card(user_input)
                if card and card.card_type != CardType.SPLIT:
                    break
                print("Enter non-split card")

            env.current_card = card
            if not card.is_pink:
                env.state.subway_count += 1
            card_name = ("PINK " if card.is_pink else "") + (
                "JOKER" if card.card_type == CardType.JOKER else
                card.symbol.name if card.symbol else ""
            )
            print(f"Follow-up: {card_name}")

        s = env._get_observation()
        m = env.get_action_mask()
        action, _, _ = agent.act(s, m, deterministic=True)
        valid_moves = env._get_valid_moves_by_connection()

        if action == 0 or not valid_moves:
            print("\n>>> AGENT PASSES")
            if env.state.split_mode:
                env.state.clear_split_mode()
                print("    (Split opportunity lost)")
        else:
            conn_idx = action - 1
            if conn_idx in valid_moves:
                from_id, to_id, is_double = valid_moves[conn_idx]
                was_branch = env.state.split_mode
                env.state.make_move(from_id, to_id, is_double)
                f_st, t_st = env.map.stations[from_id], env.map.stations[to_id]
                double_str = " [DOUBLE]" if is_double else ""
                branch_str = " [BRANCH]" if was_branch else ""
                print(
                    f"\n>>> MOVE: {f_st.symbol.name}({f_st.row},{f_st.col}) → "
                    f"{t_st.symbol.name}({t_st.row},{t_st.col}){double_str}{branch_str}"
                )
                if is_double:
                    env.episode_stats["doubles_used"] += 1
                env.episode_stats["moves_per_round"][env.state.current_round] += 1
            else:
                print("\n>>> AGENT PASSES")
                if env.state.split_mode:
                    env.state.clear_split_mode()

        env.episode_stats["cards_drawn_per_round"][env.state.current_round] += 1
        show_board()

        if env.state.subway_count >= 5:
            line_score = env.state.calculate_line_score(env.state.current_line)
            print(f"\n*** ROUND {env.state.current_round + 1} COMPLETE - {color.upper()}: {line_score} pts ***")

            if env.state.current_round < 3:
                env.state.current_round += 1
                new_color = GameState.LINE_COLORS[env.state.current_round]
                print(f"\n>>> SWITCH TO {new_color.upper()} PENCIL <<<")
                env.state.start_round(env.state.current_round)
                input("\nPress Enter for next round...")
            else:
                scores = env.state.calculate_final_score()
                print("\n" + "=" * 60)
                print("GAME OVER!")
                print(f"Lines: {scores['total_lines']}")
                print(f"Stamps: +{scores['tourist_stamps']}")
                print(f"Loop: -{scores['loop_penalty']}")
                print(f"Interchange: +{scores['interchange_bonus']}")
                if scores['objectives_completed']:
                    print(f"Objectives: {scores['objectives_completed']} (+{scores['objectives_bonus']})")
                print(f"\nFINAL: {scores['final']}")
                return

        input("\nPress Enter...")


def main():
    parser = argparse.ArgumentParser(description="Next Station: Tokyo RL")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--updates", type=int, default=500, help="Number of updates for parallel training")
    parser.add_argument(
        "--parallel", type=int, nargs="?", const=8, default=None,
        help="Use parallel training with N environments (default: 8)",
    )
    parser.add_argument(
        "--self-play", type=int, nargs="?", const=8, default=None,
        help="Use self-play training with N environments (default: 8)",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--model", type=str, default="checkpoints/best.pt")
    parser.add_argument("--no-objectives", action="store_true")
    args = parser.parse_args()

    print("=" * 50)
    print("NEXT STATION: TOKYO - RL Agent")
    print("=" * 50)

    if args.interactive:
        play_interactive(args.model)
        return

    if args.debug:
        env = TokyoEnvironment()
        env.map.print_grid()
        print("\nDepartures:")
        for sid, s in env.map.stations.items():
            if s.is_departure:
                print(f"  {s.departure_color}: Station {sid} ({s.row},{s.col}) {s.symbol.name}")
        return

    if args.eval and args.resume:
        agent = PPOAgent(TokyoEnvironment.STATE_SIZE, TokyoEnvironment.MAX_ACTIONS)
        ckpt = agent.load(args.resume)
        print(f"Loaded episode {ckpt.get('episode', ckpt.get('update', 'unknown'))}, "
              f"best {ckpt.get('best', ckpt.get('elo', 'unknown'))}")
    elif args.self_play:
        trainer = train_self_play(
            n_updates=args.updates,
            n_envs=args.self_play,
            use_objectives=not args.no_objectives,
        )
        agent = PPOAgent(TokyoEnvironment.STATE_SIZE, TokyoEnvironment.MAX_ACTIONS)
        agent.load("checkpoints_selfplay/latest.pt")
    elif args.parallel:
        agent, history = train_parallel(
            n_updates=args.updates,
            n_envs=args.parallel,
            use_objectives=not args.no_objectives,
        )
        agent = PPOAgent(TokyoEnvironment.STATE_SIZE, TokyoEnvironment.MAX_ACTIONS)
        agent.load("checkpoints/best.pt")

        plt.figure(figsize=(10, 4))
        plt.plot(history, alpha=0.4)
        if len(history) > 20:
            ma = np.convolve(history, np.ones(20) / 20, mode='valid')
            plt.plot(range(19, len(history)), ma, 'r-', linewidth=2)
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.title("Training Progress")
        plt.savefig("training.png", dpi=150)
        print("Training plot saved to training.png")
    else:
        agent, history = train(episodes=args.episodes, use_objectives=not args.no_objectives)

        plt.figure(figsize=(10, 4))
        plt.plot(history, alpha=0.4)
        if len(history) > 20:
            ma = np.convolve(history, np.ones(20) / 20, mode='valid')
            plt.plot(range(19, len(history)), ma, 'r-', linewidth=2)
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.title("Training Progress")
        plt.savefig("training.png", dpi=150)
        print("Training plot saved to training.png")

    print("\nPlaying visualized game...")
    result = play_visualized(agent, "game_output", not args.no_objectives)
    print(f"\nFinal Score: {result['final_score']}")

    env = TokyoEnvironment(use_objectives=not args.no_objectives)
    viz = GameVisualizer(env.map)
    s = env.reset()
    m = env.get_action_mask()
    while True:
        a, _, _ = agent.act(s, m, deterministic=True)
        s, _, done, info = env.step(a)
        m = env.get_action_mask()
        if done:
            break
    viz.draw(env.state, f"Final: {info['final_score']} pts")
    plt.show()


if __name__ == "__main__":
    main()
