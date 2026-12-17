# SocialCOP-RL

Choose one solver for weekly desk allocation. Training, evaluation and fairness
audits run entirely with the selected solver. The RL package includes its own
weekly models and data. Neither sibling project is required.

## Setup

From this directory, create and activate a Python environment, then follow
one of the installation paths below.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### CPMpy with OR-Tools

CPMpy is the default solver. The [CPMpy model](src/socialcop_rl/backends/cpmpy.py)
uses OR-Tools CP-SAT.

```powershell
python -m pip install -e ".[cpmpy]"
socialcop-rl --monotone --steps 32 --seed 42 --save checkpoints/cpmpy.zip
socialcop-rl --evaluate checkpoints/cpmpy.zip --audit
```

### MiniZinc with Chuffed

Install the MiniZinc executable with Chuffed on PATH. The [weekly model](src/socialcop_rl/backends/weekly.mzn)
is bundled with the package.

```powershell
python -m pip install -e ".[minizinc]"
socialcop-rl --backend minizinc --monotone --steps 32 --seed 42 --save checkpoints/minizinc.zip
socialcop-rl --backend minizinc --evaluate checkpoints/minizinc.zip --audit
```

Only load trusted checkpoints. Each run also reports an equal-weight baseline
using the selected solver. Use `--reverse` to reverse the evaluation weeks.
These are small in-sample checks.

## Repeated selection on preferred days

Use `--temporal` to train a monotone policy with a selection ledger. Use
`--rounds 20` to run a separate episode with one contested desk every Monday.
The checkpoint carries the policy architecture. The ledger resets at the start
of each episode. Keep person indices consistent across weeks.

```powershell
socialcop-rl --temporal --steps 32 --seed 42 --save checkpoints/temporal42.zip
socialcop-rl --evaluate checkpoints/temporal42.zip --rounds 20 --audit
```

For each day with more interested people than desks, the [ledger](src/socialcop_rl/temporal.py)
credits each interested person with an equal claim of desks divided by applicants.
An applicant has positive weekly demand and explicitly lists that day. A win
counts when that person gets a desk on that day. Uncontested days do not count.
Each preferred day is counted separately, even if a person listed more days
than their weekly request. This capacity-based benchmark does not estimate
individual feasibility. Claims can exceed actual wins if some desks remain
empty or are assigned to people outside the applicant group.

The policy observes tanh(cumulative wins minus cumulative claims). A shared
positive coefficient subtracts this feature from the actor's score when demand
is positive. Holding all other inputs fixed, a higher surplus can only lower
or preserve the mean priority. By default the ledger leaves the reward and solver rules
unchanged. Equal win counts over a finite episode are not guaranteed.
The CLI reports cumulative wins, claims and balances under `contested_days`.
The separate `repeated_mondays` experiment reports zero-based winner indices.

### Self-attention across stakeholders

Use `--attention` in place of `--temporal` to train a temporal policy with
single-head self-attention inspired by the Door Bandit experiment.

```sh
socialcop-rl --attention --compensate --steps 32 --seed 42 --save checkpoints/attention42.zip
socialcop-rl --evaluate checkpoints/attention42.zip --compensate --rounds 20
```

The actor retains each person's embedding and adds a weighted sum of other
and own embeddings. The shared scorer sees this individual result alongside
the group summary. Only demand and utility enter actor attention, preserving
the monotone effects of coverage and selection history. The critic attends
to all features and pools across people. Neither uses position embeddings.
Attention uses quadratic memory in group size. Existing Deep Sets checkpoints
keep their original architecture.

### Compensating for past missed opportunities

Pass `--compensate` when training with `--temporal` or evaluating a temporal
checkpoint. This option applies per run and must be specified again on load.

```sh
socialcop-rl --evaluate checkpoints/temporal42.zip --compensate --rounds 20
python -m socialcop_rl.replay_audit checkpoints/temporal42.zip --compensate
```

For each person, let D be the positive part of past claims minus past wins,
rounded to hundredths of a day. Let W count this week's contested preferred
days awarded to that person. After maximizing minimum utility and then the
minimum cumulative coverage percentage, the solver maximizes the sum of
min(D, W). The regularized policy score breaks remaining ties. When any
repayment is possible, this costs an additional optimization pass. The
reward is unchanged. The ledger resets each episode.

The replay reports `outstanding_claims`, the sum of positive deficits after
the final week, without rounding. Run again without `--compensate` using the
same seeds and backend to measure the effect. Weekly optimization cannot
guarantee that every deficit will eventually be cleared.

## Changing stakeholders

Give each person a stable UUID from your application. Reuse it for new weekly
requests and partner references. Only numerical features enter the policy.

```python
from uuid import uuid4
from stable_baselines3 import PPO
from socialcop_rl.desks import Stakeholder, Week
from socialcop_rl.session import AllocationSession

policy = PPO.load("checkpoints/temporal42.zip", device="cpu").policy
session = AllocationSession(policy, backend="cpmpy", compensate=True, seed=42)
alice = Stakeholder(uuid4(), demand=1, wanted=(0,))
bob = Stakeholder(uuid4(), demand=1, wanted=(0,))
carol = Stakeholder(uuid4(), demand=1, wanted=(0,))

for people in ([alice, bob], [bob], [carol, bob, alice]):
    schedule = session.allocate(Week.from_stakeholders(1, 4, people))
print(schedule[alice.id], session.history[alice.id])
```

The session stores cumulative demand, capped service, last normalized utility,
wins and claims in memory. An absent person accrues no claims. New IDs have
empty histories. Duplicate IDs and references to absent partners are rejected.
Weekdays start at zero. Use `backend="minizinc"` for a MiniZinc session.

The session adapts a trained policy to the current group size for inference.
Gym training still requires a fixed number of rows, but the people and their
order can change. Step information includes `ids` for the completed schedule
and `next_ids` for the returned observation. Reset starts a fresh episode.
Legacy array inputs without IDs assume a fixed roster in the original order.

## How allocation works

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
- The solver maximizes the minimum weekly utility, then minimum cumulative
  coverage in whole percentage points, then weighted utility minus 200 per
  squared missing day per person. Only proven optima are accepted. CPMpy models
  weekday attendance and assigns interchangeable desk IDs afterwards. MiniZinc
  explicitly chooses desks. Desks are interchangeable.

## Verification

### Transfer a trained policy to larger groups

From the activated RL environment, use the five-person checkpoint from
the temporal experiment above.

```powershell
python -m socialcop_rl.population_audit checkpoints/temporal42.zip
python -m socialcop_rl.population_audit checkpoints/temporal42.zip --split
```

`policy.for_population(n)` builds an inference policy with resized Gym spaces
and copies all learned tensors strictly. The original PPO model and optimizer
are unchanged. The audit verifies tensor equality, then makes real desk
assignments for 20 weeks. Everyone attends once per week. There is one desk
per five people per day. By default everyone prefers Monday. With `--split`,
three fifths prefer Monday and two fifths Tuesday. Counts refer to successful
preferred-day requests within each group.

The CPMpy audit defaults to 5, 10, 20 and 100 people. MiniZinc retains its
32-bit objective guard and defaults to 5, 10 and 20 with `--backend minizinc`.
Use `--sizes 10 20`, `--rounds` and `--seed` to change the experiment.
The symmetry check uses an asymmetric synthetic observation and all 120
orders for five people or 120 sampled permutations for each larger group.
The experiment scales capacity with group size. It does not establish
performance on unrelated tasks or arbitrary demand distributions.

### Does agent order change a PPO update?

Run `python -m socialcop_rl.training_audit` for CPMpy or add
`--backend minizinc` for a standalone MiniZinc run. The audit creates
temporary policies in memory and leaves saved checkpoints untouched.

For each policy, the [training audit](src/socialcop_rl/training_audit.py)
records eight transitions. It replays that rollout for all 120 permutations
of five people. Each replay starts from the same weights and optimizer state
and uses the same minibatch order. Observations and actions move together.
Rewards, returns, advantages and stored joint log probabilities stay fixed.
The first replay uses the original person order.

The report gives maximum absolute differences from that first replay for
the clipped gradients entering Adam at each of four steps, final parameters,
Gaussian means and standard deviations, and critic predictions on a common
set of observations. The temporal policy must stay within 1e-5 on CPU.
Standard PPO is a position-sensitive control with its own rollout. Its
replay deliberately keeps the original log probabilities to test the
symmetry assumption. This is a sensitivity test, not a reward benchmark.

This checks one fixed training batch. Independently sampled actions, solver
ties and different trajectories can lead to different models in longer runs.

### Who gets the desk?

`--audit` checks the actual Monday winner for five identical people and one
desk under all 120 solver orders. Each person must win 24 times. The policy
audit also checks actor means, shared exploration and critic values over all
120 reorderings of each observed five-person state.

### Replay with changing demand and capacity

Run `python -m socialcop_rl.replay_audit checkpoints/temporal42.zip --backend cpmpy`
with a trusted five-person temporal checkpoint. Choose `--backend minizinc`
for an independent MiniZinc run. By default five seeds each run 20 weeks
of a repeating four-week scenario with one to three desks, varying requests,
directed partner preferences and a temporary week of zero demand for one person.

Each episode is replayed with all five people moved to new positions.
The same people draw the same solver slots in both runs. The audit checks
policy priorities within 1e-5 and exact schedules and histories after
mapping back to person identities. The output lists demand coverage,
contested wins and equal-share claims in original order. Claims reflect
capacity and interest alone. Other constraints may prevent meeting them.

Run `python -m unittest discover -s test -v` in the selected environment.
The [solver tests](test/test_backends.py) recompute utilities from schedules,
check capacities and verify that relabeling preserves directed partner
preferences. Each solver is tested independently. Uninstalled backends skip.
