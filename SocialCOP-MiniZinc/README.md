
<!-- Improved compatibility of back to top link: See: https://github.com/othneildrew/Best-README-Template/pull/73 -->
<a name="readme-top"></a>



[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]



<!-- PROJECT LOGO -->
<br />
<div align="center">

<h1 align="center">SocialCOP</h1>

  <p align="center">
    Most optimization algorithms aim to allocate limited resources among a set of agents. If human stakeholders are benefitting or suffering from this allocation, it is required to add a social perspective to the goal of efficient optimized allocation. SocialCOP introduces a library to integrate social choice concepts to a variety of existing MiniZinc optimization problems.
    <br />
  </p>
</div>

[Repository overview](../README.md) ? [CPMpy implementation](../SocialCOP-CPMpy/README.md) ? [Concepts](docs/general.md)

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#mapping">Mapping</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project
Many real-world combinatorial optimization problems dealing with the sharing of constrained resources involve multiple objectives belonging to their respective stakeholders. Examples thereof include shared mobility (carpooling, organizing collective trips, choosing which sites to visit and in what order), hoteling systems for shared office space (allocating desks to employees, respecting WFH restrictions or making joint reservations), shared manufacturing, or managing the charging of electric vehicles (EVs) in a shared parking lot. We call them collective combinatorial optimization problems. Aggregating stakeholders’ goals in a socially desirable way (e.g., fairness, proportional access, respect for democratic majority) while balancing this with other overarching goals is challenging. We therefore introduce a reusable library of constraints (e.g., envy-freeness or utilitarianism) and search procedures derived from social choice and fair division theory for a generic modeling language such as e.g. MiniZinc.


<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- GETTING STARTED -->
## Getting Started

Please follow this guideline to install SocialCOP and use the different social choice concept in your existing MiniZinc problem.

### Prerequisites
Please install MiniZinc-python with the DZN flag activated
* MiniZinc

    ```sh
    pip install minizinc[dzn]
    ```


### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/AImotion-Bavaria/SocialCOP.git
   cd SocialCOP/SocialCOP-MiniZinc
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Tests

Install MiniZinc with Gecode and make `minizinc` available on PATH. Install
`python -m pip install "minizinc[dzn]"` in the active Python environment.
Run from the MiniZinc project directory with
`python -m unittest discover -s test -p "*_test.py" -v`.

On Windows, `./test.ps1` also detects a local `.venv` and falls back to
the portable solver in `../.tools/mzn/{app}/` when MiniZinc is absent from PATH.
The suite exercises the base models, infeasible selection, Pareto fronts
and Rawls maximin optimality. Tied optima may be returned in any order.

### Reinforcement learning experiments

Run experiment scripts from the MiniZinc project directory. The [RL entry point](src/experiments/experiment_runner_rl.py)
reads [test.json](src/experiments/test.json). The [classic runner](src/experiments/experiment_runner.py)
uses [test_classic.json](src/experiments/test_classic.json). RL scripts require additional
packages including Stable-Baselines3, Gymnasium, Optuna and TensorBoard.
The former `src/stable_baselines` agents now live in [SocialCOP-SymRL](../SocialCOP-SymRL/).
Training logs, local databases and checkpoints are excluded from the working tree
of the merge commit. Historical outputs remain in commit `b5efab9`.

### Fairness by construction in PPO

The [shared RL package](../SocialCOP-RL/README.md) provides the policies,
environment, CPMpy default backend and cross-backend audits. The commands
below remain available for the original MiniZinc experiments in this checkout.

The [equivariant policy](../SocialCOP-RL/src/socialcop_rl/policy.py) treats each person as
one row of the aligned `required`, `received` and `valuation` vectors.
For any permutation matrix P, the Gaussian action law satisfies
π(· | PX) = P₍*₎ π(· | X), where P₍*₎ permutes the action coordinates.
The value estimate satisfies V(PX) = V(X).

Each row uses the same encoder hᵢ = φ(xᵢ). The group context c is the mean
of all hᵢ. The actor computes μᵢ = ψ(hᵢ, c) with a shared scorer and one
learned standard deviation for every coordinate. The critic sees only c.
Permuting rows preserves c and permutes the means for every choice of
parameters. Independent samples can differ even for identical people.
The guarantee covers the policy. Input features, reward design, rounding
and solver tie-breaking still need separate evaluation for allocation fairness.

From this directory with MiniZinc and Chuffed on PATH, use a separate environment.

```powershell
python -m venv .venv-rl
.\.venv-rl\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv-rl\Scripts\python.exe -m unittest discover -s test_rl -v
.\.venv-rl\Scripts\python.exe src/experiments/audit_equivariance.py
```

The [audit](src/experiments/audit_equivariance.py) compares standard PPO and
the equivariant policy on four observations from the table assignment model.
It reports maximum absolute errors across all 120 permutations before and
after a four-step rollout and one PPO update (CPU, seed 42). The tolerance
is 1e-5. This checks symmetry, not convergence or allocation quality.

For a full Optuna experiment, run
`python src/experiments/experiment_runner_normalized.py --equivariant`
in the activated environment. Omitting the flag selects the original PPO
architecture. The normalized runner uses fractions of the five weekdays
for requested and received days. Observations describe the previous
allocation, with zero initialization at reset.

### Demand-aware allocation over several weeks

The [training script](src/experiments/train_fair.py) runs a separate experiment
with the bundled five-day desk model. From this directory, activate the RL
environment above and put Chuffed, Gecode and MiniZinc on PATH.

```powershell
python src/experiments/train_fair.py --compare --steps 32 --seed 42 --save src/experiments/trained_models/fair_balanced_seed42.zip
python src/experiments/train_fair.py --compare --reverse --evaluate src/experiments/trained_models/fair_balanced_seed42.zip
python -m unittest discover -s test_rl -v
```

The new policy expects the current request as a fraction of five days,
cumulative coverage in `received`, and the previous utility divided by its
model-specific upper bound in `valuation`. Each episode visits every instance
once, shuffled during training. Person indices must identify the same people
throughout the episode. A person with no prior demand starts at full coverage.
Surplus days cannot offset unmet demand in another week.

The actor starts with a priority based on current demand and past shortfalls.
It learns a correction using shared person features, group means and maxima.
The critic has its own encoder. The training reward combines weekly fulfillment
(50%), worst cumulative coverage (30%) and mean normalized utility (20%),
then subtracts the fraction of person-days assigned beyond requests.

The [solver](../SocialCOP-RL/src/socialcop_rl/backends/minizinc.py) first maximizes the lowest weekly
utility, then the lowest cumulative coverage rounded down to whole percentage
points. Among ties it maximizes weighted utility minus 200 per squared day of
unmet demand per person. The coefficient equals the largest policy weight.
The priorities are guaranteed for the current week only. The solver rejects
results without a proof of optimality. A policy checkpoint alone does not
include these constraints.

Use the equal-weight run to isolate the effect of learned weights under the
same solver rules. The original equivariant baseline uses its original reward,
observations and solver. The four weeks are reused for evaluation. Reversing
them tests sensitivity to ordering, not generalization to unseen instances.

### Monotone priority for unmet demand

Run `python src/experiments/train_fair.py --monotone --steps 32 --seed 42 --save src/experiments/trained_models/fair_monotone_seed42.zip`
to train the optional [monotone policy](../SocialCOP-RL/src/socialcop_rl/policy.py). The
default policy and its checkpoints remain available.

Let dᵢ be current demand, cᵢ cumulative coverage and uᵢ the last utility.
The actor computes a bias bᵢ and slope parameter sᵢ from (dᵢ, uᵢ) and
permutation-invariant group summaries of these pairs. The Gaussian mean is

    μᵢ = tanh(bᵢ + softplus(sᵢ) · 1[dᵢ > 0] · (1 − cᵢ)).

Only the final term sees coverage. Holding demand, utility and all other
inputs fixed gives

    ∂μᵢ/∂cᵢ = −(1 − μᵢ²) · softplus(sᵢ) · 1[dᵢ > 0] ≤ 0.

The other means are unchanged. The critic can use the full history features.
The shared exploration scale preserves stochastic ordering. Clipping and
integer conversion preserve weak ordering under identical noise. Independent
draws may differ. The guarantee concerns the policy priority. Feasibility,
higher-priority solver objectives and tie-breaking also affect actual days.
The tests sweep 101 coverage levels per person before and after PPO training
and after checkpoint reload, alongside all 120 permutations for five people.

### Position-independent desk allocation

`FairAllocationEnv.step` draws a fresh uniform permutation of people before
every weekly solve. Each solver slot receives the corresponding policy weight,
past demand and credited days. The [desk model](src/models/table_assignment/table_assignment_slots.mzn)
looks up that person's preferences and maps both ends of each partner relation.
The environment restores the original person order for the full desk schedule
in `info["schedule"]`, received days, utilities and subsequent observations.
The standard MiniZinc entry point uses the identity order.

Let S be the solver, P a uniform random permutation, and x the complete
person-indexed inputs. The returned allocation is P⁻¹ S(Px). For a relabeling Q,
the permutation P Q is also uniform. Therefore the distribution of the
allocation for Qx is the distribution for x with its people relabeled by Q.
This assumes an equivariant policy, consistent relabeling of all data and
solver behavior depending only on the remapped instance. Solver randomness
must be independent of external identities. Numerical comparisons use a
tolerance. The lottery does not sample all optimal schedules uniformly.

The [one-desk audit](src/experiments/audit_positions.py) checks who actually
gets Monday. Five people have identical preferences and each needs one day.
Run from the MiniZinc project in the activated RL environment.

```powershell
python src/experiments/audit_positions.py
```

Pass `--model <trusted-checkpoint.zip>` to test a trained policy. With a
deterministic solver, each person should win 24 of the 120 possible draws.
The exhaustive audit uses `step_with_order` for replay. Use `step` for
ordinary decisions. Set a seed once for repeatable experiments. Reusing the
same seed at every reset repeats the lottery and can favor the same person.
Relabeling people preserves selection probabilities. It need not pick the
same winner on two independent draws or ensure equal counts in a short run.

### Mapping
To connect your MiniZinc problem to the social choice building blocks, a social mapping file is required. It can be expressed using a JSON file. This file is required to map the fixed concepts to the respective names in your model formulation at hand. Required hooks like the array of agents taking part in the distribution, an array of utility decision variables, as well as the names of share functions and share utilities can therefore be named according to the underlying problem and do not need to be the same for all models.

Example:
```{
 "agents_array" : "Agents",
 "utility_array" : "utilities",
 "num_agents" : "n_agents",
 "main_variables": ["assigned"]
 }
```
<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE EXAMPLES -->
## Usage

### Runners
#### Envy-Freeness
Envy-Freeness is given if no agent envies the distribution of another agent. To integrate it into your existing MiniZinc model, you can use the following code.
```def envy_free(model : Model, social_mapping : dict, solver : Solver):
    if not SHARE_FUNCTION in social_mapping: # it is not  a division problem
        return None
    simple_runner = prepare_envy_free_runner(social_mapping)
    simple_runner.timeout = TIME_LIMIT_EVAL
    result = simple_runner.run(model, solver)
    return result
```
#### Rawls Runner
Rawls runner is searching for the best result for the worst-off agent. To integrate it into your existing MiniZinc model, you can use the following code.
```def rawls(model: Model, social_mapping, solver: Solver):
    simple_runner = prepare_rawls_runner(social_mapping)
    simple_runner.timeout = TIME_LIMIT_EVAL
    result = simple_runner.run(model, solver)
    return result
```

#### Nash
The Nash welfare is searching for the highest product of utilities. To integrate it into your existing MiniZinc model, you can use the following code.
```def nash(model : Model, social_mapping : dict, solver : Solver):
    simple_runner = prepare_nash_runner(social_mapping)
    simple_runner.timeout = TIME_LIMIT_EVAL
    result = simple_runner.run(model, solver)
    return result
```
#### Leximin
This runner is iteratively searching for rawls solution for all agents. The worst-off agent is maximized, followed by the second-worst agent in the next iteration. This is continued until all utilities for agents are optimized. To integrate it into your existing MiniZinc model, you can use the following code.
```def leximin(model: Model, social_mapping, solver: Solver):
    simple_runner = prepare_leximin_runner(social_mapping)
    simple_runner.debug = True
    simple_runner.debug_dir = create_debug_folder(os.path.dirname(__file__))
    simple_runner.timeout = TIME_LIMIT_EVAL
    result = simple_runner.run(model, solver)
    return result
```
#### Utilitarian Runner
Utilitarianism is searching for the result with the maximum overall utility. To integrate it into your existing MiniZinc model, you can use the following code.
```def utilitarian(model : Model, social_mapping : dict, solver : Solver):
    simple_runner = prepare_utilitarian_runner(social_mapping)
    if SHARE_FUNCTION in social_mapping: # it is a division problem - I want to record envy counts as well
        simple_runner.add(envy_freeness_mixin)
    simple_runner.timeout = TIME_LIMIT_EVAL

    result = simple_runner.run(model, solver)
    return result
```
#### Combination  of social choice concepts
If you want to combine different social choice concepts e.g. Utilitarianism and Envy-Freeness you can implement it as follows:
```def utilitarian_envy_free(model : Model, social_mapping : dict, solver : Solver):
    if not SHARE_FUNCTION in social_mapping: # it is not  a division problem
        return None

    simple_runner : SimpleRunner = prepare_utilitarian_runner(social_mapping)
    simple_runner.model += [envy_freeness_mixin, enforce_envy_freeness]
    simple_runner.timeout = TIME_LIMIT_EVAL

    result = simple_runner.run(model, solver)
    return result
```


<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ROADMAP -->
## Roadmap


See the [open issues](https://github.com/AImotion-Bavaria/SocialCOP/issues) for a full list of proposed features (and known issues).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- CONTACT -->
## Contact

Alexander Schiendorfer - Alexander.Schiendorfer@thi.de

Julia Ruttmann - jur9766@thi.de

Project Link: [https://github.com/AImotion-Bavaria/SocialCOP](https://github.com/AImotion-Bavaria/SocialCOP)

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* []() This project is being carried out within the Master of Applied Research in Engineering Sciences program of Technische Hochschule Ingolstadt.


<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/AImotion-Bavaria/SocialCOP.svg?style=for-the-badge
[contributors-url]: https://github.com/AImotion-Bavaria/SocialCOP/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/AImotion-Bavaria/SocialCOP.svg?style=for-the-badge
[forks-url]: https://github.com/AImotion-Bavaria/SocialCOP/network/members
[stars-shield]: https://img.shields.io/github/stars/AImotion-Bavaria/SocialCOP.svg?style=for-the-badge
[stars-url]: https://github.com/AImotion-Bavaria/SocialCOP/stargazers
[issues-shield]: https://img.shields.io/github/issues/AImotion-Bavaria/SocialCOP.svg?style=for-the-badge
[issues-url]: https://github.com/AImotion-Bavaria/SocialCOP/issues
[license-shield]: https://img.shields.io/github/license/AImotion-Bavaria/SocialCOP.svg?style=for-the-badge
[license-url]: https://github.com/AImotion-Bavaria/SocialCOP/blob/master/LICENSE.txt
