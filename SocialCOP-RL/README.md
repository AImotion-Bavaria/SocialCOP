# SocialCOP-RL

Train a PPO policy for weekly desk allocation with [CPMpy and OR-Tools](src/socialcop_rl/backends/cpmpy.py)
by default. The optional [MiniZinc and Chuffed backend](src/socialcop_rl/backends/minizinc.py)
uses the same observations, policy checkpoint, reward, objective and person lottery.
The existing single-assignment CPMpy model and web application are independent.

## Run from this directory

Use a fresh Python environment. The default experiment needs no MiniZinc installation.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
socialcop-rl --monotone --steps 32 --seed 42 --save checkpoints/monotone42.zip
socialcop-rl --evaluate checkpoints/monotone42.zip --audit
python -m unittest discover -s test -v
```

For comparison, use an editable install in this repository. Keep the sibling
`SocialCOP-MiniZinc` directory in place and put MiniZinc with Chuffed on PATH.

```powershell
python -m pip install -e ".[minizinc]"
socialcop-rl --evaluate checkpoints/monotone42.zip --compare --audit
socialcop-rl --backend minizinc --steps 32 --monotone --compare
```

Only load trusted checkpoints. The CLI uses the chosen backend for training.
`--compare` evaluates one set of learned weights on both backends. Each run
also evaluates equal weights under the same solver rules. Use `--reverse` to
reverse the evaluation weeks. These are small in-sample checks. They do not
measure generalization to new people or requests.

## What is shared

- [Weeks](src/socialcop_rl/weeks.json) contain requests, preferred weekdays,
  breaks, directed partner preferences, capacity and home-office limits.
  Days and partner indices start at zero. Person identities persist across weeks.
- [The environment](src/socialcop_rl/allocation.py) observes this week's demand,
  cumulative coverage and previous utility. Credit is capped at demand each week.
  Reward combines fulfillment, worst coverage and mean normalized utility with
  weights 0.5, 0.3 and 0.2, then subtracts the fraction of excess person-days.
- [The actor](src/socialcop_rl/policy.py) scores people with shared parameters.
  The critic pools across people. With `--monotone`, lower previous coverage
  cannot reduce the person's mean priority when other inputs stay fixed.
- [The adapter](src/socialcop_rl/desks.py) draws a fresh random solver order,
  reindexes both ends of partner relations, and restores schedules and utilities
  to the original order. This targets equal selection probabilities under
  relabeling. Individual draws and equally optimal schedules can differ.
- Both solvers maximize the minimum weekly utility, then minimum cumulative
  coverage in whole percentage points, then weighted utility minus 200 per
  squared missing day per person. Only proven optima are accepted. CPMpy models
  weekday attendance and assigns interchangeable desk IDs afterwards. MiniZinc
  explicitly chooses desks. The equivalence assumes no desk-specific preferences.

## Verification

`--audit` checks the actual Monday winner for five identical people and one
desk under all 120 solver orders. Each person must win 24 times. The policy
audit also checks actor means, shared exploration and critic values over all
120 reorderings of each observed five-person state.

[Backend tests](test/test_backends.py) recompute utilities and objective tiers
from schedules, check capacities, and compare solver optima including a case
with directed partner preferences. Cross-backend tests skip when MiniZinc is
unavailable. The [original experiments](../SocialCOP-MiniZinc/README.md)
remain usable from the source checkout.
