# Next Station: Tokyo RL Agent

A PPO-based reinforcement learning agent for [Next Station: Tokyo](https://boardgamegeek.com/boardgame/372684/next-station-tokyo).

## Installation

```bash
pip install torch numpy matplotlib
```

## Quick Start

```bash
# Evaluate pre-trained model
python main.py --eval --resume example-checkpoints/latest.pt

# Interactive mode - you draw cards, agent plays
python main.py --interactive --model example-checkpoints/best.pt

# Train with self-play (recommended)
python main.py --self-play 8 --updates 1000

# Train parallel (single agent, no opponent)
python main.py --parallel 16 --updates 500

# Train sequential
python main.py --episodes 3000
```

## Pre-trained Checkpoints

The `example-checkpoints/` directory contains:
- `best.pt` - highest scoring model during training
- `final.pt` - model after training completed  
- `latest.pt` - most recent checkpoint

## Options

| Flag              | Description                                        |
|-------------------|----------------------------------------------------|
| `--eval`          | Evaluate model (use with `--resume`)               |
| `--resume PATH`   | Load model from PATH                               |
| `--interactive`   | You draw cards, agent plays                        |
| `--model PATH`    | Model for interactive mode                         |
| `--self-play [N]` | Self-play training with N envs + ELO (default: 8)  |
| `--parallel [N]`  | Parallel training with N envs (default: 8)         |
| `--updates N`     | Update steps for parallel/self-play (default: 500) |
| `--episodes N`    | Episodes for sequential training (default: 3000)   |
| `--no-objectives` | Disable shared objectives                          |
| `--debug`         | Show station grid layout                           |

## Self-Play Training

The `--self-play` mode trains agents by competing against historical versions of themselves:

- Both agents draw the same cards but build separate networks
- Winner determined by final score comparison
- Reward: `tanh((score_A - score_B) / 20)` for smooth gradients
- ELO rating tracks actual improvement
- Opponent pool stores checkpoints to prevent forgetting

Outputs saved to `checkpoints_selfplay/`:
- `latest.pt`, `final.pt` - trained models
- `opponents/` - historical checkpoints
- `training_selfplay.png` - ELO and margin plots

## Interactive Mode

Enter cards when prompted. Agent decides moves.

**Card input:** `c` circle, `t` triangle, `s` square, `p` pentagon, `j` joker, `x` split  
**Pink cards:** prefix with `p` (e.g., `pc` = pink circle)

**Commands:** `v` view board, `g` grid, `o` objectives, `q` quit

```
Enter card: t
>>> MOVE: SQUARE(1,4) → TRIANGLE(0,1)

Enter card: x
Split activated!
Follow-up card: pc
>>> MOVE: TRIANGLE(0,1) → CIRCLE(0,0) [BRANCH]
```

## Scoring

- **Per line:** districts × max stations in one district
- **Interchanges:** +5 (3 lines), +15 (4 lines), +30 (5 lines)
- **Tourist stamps:** +5 or +10 per outer district interchange
- **Objectives:** +10 each
- **Loop penalty:** -3 per unconnected green station

## Results

![img.png](img.png)
