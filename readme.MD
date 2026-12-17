# SocialCOP

SocialCOP helps model resource allocation problems where the distribution of
benefits matters. Choose an implementation based on how you want to work.

| Implementation | Start here | Examples and reference |
| --- | --- | --- |
| [MiniZinc](SocialCOP-MiniZinc/README.md) | Add fairness constraints and search procedures to MiniZinc models | [Models](SocialCOP-MiniZinc/src/models/) · [Examples](SocialCOP-MiniZinc/src/examples/) · [Concepts](SocialCOP-MiniZinc/docs/general.md) |
| [CPMpy](SocialCOP-CPMpy/README.md) | Build models in Python or run the interactive web application | [Examples](SocialCOP-CPMpy/examples/) · [Evaluation](SocialCOP-CPMpy/evaluation/README.md) |
| [Reinforcement learning](SocialCOP-RL/README.md) | Train a position-independent PPO policy with CPMpy and compare it with MiniZinc | [Policies](SocialCOP-RL/src/socialcop_rl/policy.py) · [Backends](SocialCOP-RL/src/socialcop_rl/backends/) |

## Development

Each implementation has its own dependencies, source tree and tests. Run
commands from the corresponding project directory. In VS Code, choose
**File > Open Folder** and select the repository root (`SocialCOP`) to see all three projects.

### MiniZinc

Install the MiniZinc command-line tools and the Python dependencies described
in the [setup guide](SocialCOP-MiniZinc/README.md#getting-started).

```sh
cd SocialCOP-MiniZinc
python -m unittest discover -s test -p "*_test.py"
```

Scripts that previously used the repository root as the working directory
should now run from `SocialCOP-MiniZinc/`. The former `doc/` is now
[`SocialCOP-MiniZinc/docs/`](SocialCOP-MiniZinc/docs/).

### CPMpy

With the project's Python environment active and Node.js installed, run
the Python and browser tests separately.

```sh
cd SocialCOP-CPMpy
python -m pytest
node --test test/ui/*.cjs
```

The [Python library](SocialCOP-CPMpy/src/socialcop_cpmpy/) and
[web application](SocialCOP-CPMpy/src/socialcop_web/) share the same package
configuration. Start the installed application with `socialcop-web`.
