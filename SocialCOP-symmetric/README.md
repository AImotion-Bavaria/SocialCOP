# SocialCOP symmetric door bandit

Can a PPO agent choose the marked door when it has never been rewarded at
that position? Can it still do so when an extra door appears?

This standalone experiment adapts the [original environment](../SocialCOP-MiniZinc/src/stable_baselines/agents/door_bandit.py)
and [pooled attention policy](../SocialCOP-MiniZinc/src/stable_baselines/agents/door_bandit_custom_agent_attention.py).
It uses Gymnasium's seeded random generator. No solver or sibling package is required.

## Run from this directory

Use Python 3.10+ in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --seeds 42 --sizes 5 6
python experiment.py > my_results.csv
```

The last command repeats the protocol in [results.csv](results.csv). CPU
runs use one Torch thread and seeds 0, 1 and 42. Each model starts from
scratch on five doors for 1,024 PPO steps (128 steps per rollout, batch 64,
four epochs, learning rate 0.003). Set --steps to a positive multiple of 128.
The one-hot observation reveals the prize. Choosing it earns +100, otherwise
-1, and the episode ends. During training only doors 2 through 5 can win.

## Four policies

- **mlp** uses Stable-Baselines3's standard PPO MLP.
- **pooled** reproduces the original single-head architecture with PyTorch
  attention. Averaging before the action head removes the prize location.
  The head can still learn a different constant preference for each door.
- **sets** applies one shared encoder and scorer to every door. Each scorer
  sees its own embedding and the group mean.
- **attention** adds single-head self-attention without positional embeddings
  and a residual connection before the shared scorer. The critic pools rows.

The last two policies output one logit per door directly. Their categorical
probabilities satisfy p(Px) = P p(x), and their values satisfy V(Px) = V(x)
up to rounding. These properties alone do not guarantee successful learning.
For a new size we rebuild the spaces and load the same learned tensors
strictly, without retraining. Fixed-size heads are marked fixed_size in CSV.

## Experiments and results

Evaluation enumerates every possible prize position uniformly. Greedy
accuracy splits ties within 1e-6 equally. first_door measures this accuracy
only at the held-out first position. prize_probability is the mean probability
of the correct action, i.e. expected accuracy when sampling from the policy.

| Model | Greedy, 5 doors | Held-out door | Greedy, 6 doors | Sampling, 6 doors |
|---|---:|---:|---:|---:|
| MLP | 80% | 0% | fixed size | fixed size |
| Pooled attention | 20% | 0% | fixed size | fixed size |
| Deep Sets | 100% | 100% | 100% | 73.5% |
| Equivariant attention | 100% | 100% | 100% | 33.6% |

These are three-seed averages from the included run. Both equivariant
policies also ranked the prize first at 10, 20 and 100 doors. Sampling
accuracy at 100 doors averaged 18.8% and 4.1% respectively. A correct
ranking can coexist with low confidence as more alternatives are added.

For each prize location we check all 120 permutations at five doors and
all 720 at six. Larger sizes use 120 seeded permutations. actor_error is
the largest absolute probability discrepancy. scaled_critic_error divides
each value discrepancy by max(1, abs(original value)) before taking the
maximum. The run fails above 1e-5 for either equivariant model. Tests also
exercise non-one-hot inputs, checkpoint reload and unchanged transfer weights.
