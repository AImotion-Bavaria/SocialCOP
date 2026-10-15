# SocialCOP for CPMpy

This folder is the CPMpy counterpart of the MiniZinc implementation in the
repository root. It is independent: neither the `minizinc` Python package nor a
MiniZinc installation is required.

## Setup

```powershell
cd SocialCOP-CPMpy
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
pytest
```

Open `SocialCOP.code-workspace` from the repository root to see the MiniZinc
and CPMpy implementations as separate workspace folders.

The folder is deliberately named `SocialCOP-CPMpy` rather than `cpmpy`, because
a project folder named `cpmpy` would shadow the installed Python package when
commands are run from the repository root.

## OSIRIS-X web prototype

The repository includes a local participatory decision-support demonstrator
based on the OSIRIS-X project concept. Its primary scenario allocates scarce
automotive development resources—development vehicles, test benches, and test
environments—to competing projects. All bundled scenario data is synthetic; no
BMW production data is included. It supports:

- interactive participants, resources, capacities, and preference ratings;
- utilitarian, Rawls/max-min, exact discrete Leximin, and Nash objectives;
- optional envy-freeness and minimum-utility constraints;
- side-by-side Utilitarian, Rawls, Leximin, envy, proportionality, Nash, and
  Gini metrics with a fairness-efficiency trade-off view;
- technical compatibility constraints (rating `0` means incompatible);
- a weekly planning horizon with project milestones and per-platform
  availability windows, with the result rendered as an allocation calendar;
- drag-and-drop rescheduling in the allocation calendar; each manual move is
  added as a hard Human-in-the-loop constraint and revalidated by CPMpy, with
  MUS/MCS feedback when the requested move is infeasible;
- solver-backed assignment explanations and counterfactual alternatives;
- an MUS and an MCS when selected requirements are infeasible;
- stakeholder-oriented views for resource managers, project leads, and team
  leads.

Start it from PowerShell:

```powershell
cd C:\Users\ruttmann\Documents\GitHub\SocialCOP\SocialCOP-CPMpy
.\.venv\Scripts\python.exe -m socialcop_web.server
```

The browser opens at <http://127.0.0.1:8000>. Stop the server with `Ctrl+C`.
Use `--no-browser` to prevent automatic browser opening or `--port 8080` to
select another port.

The prototype uses deterministic, solver-backed explanations. Chat input is
parsed by the configured local Ollama service; CPMpy computes every conclusion.

### Natural-language queries backed by CPMpy

The chat uses local Ollama only to translate a question into a structured query
(action, project, platform/week). It never uses LLM-generated explanations.
The server validates names against the scenario and rebuilds the CPMpy model.
Supported queries are current allocation/metrics, current conflicts, and a
counterfactual assignment to a specific platform/week. Ambiguous or unsupported
queries require clarification. The recognized query is displayed for review.

A counterfactual is optimized with an additional assignment constraint. If it is
feasible, the response lists reassignments and the objective change. Otherwise,
`cpmpy.tools.explain.mus` and `mcs` compute a conflict and correction set over
named constraint groups. Answers use deterministic text templates. Proposed
corrections are diagnostic only; chat queries never change the current plan.
The server accepts scenario inputs, not client-provided claims about feasibility.
The chat uses the last calculated scenario, including drag-and-drop locks.

```powershell
ollama pull llama3.2:3b
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "llama3.2:3b"
$env:OLLAMA_TIMEOUT_SECONDS = "180"
.\.venv\Scripts\python.exe -m socialcop_web.server
```

Ollama defaults to `http://127.0.0.1:11434` (`OLLAMA_BASE_URL` can override this).
No API key is needed. The `/api/chat` route replaces `/api/llm/explain`.
The old free-form explanation helper is no longer exposed by the web server.
Example: "Kann ADAS Integration Versuchstraeger A in KW 12 erhalten?"

### Flexible model extension through natural language

Next to the project/platform buttons, select **+ Regel hinzufuegen** and describe
an additional condition. This works before the first allocation calculation.
Ollama receives a catalog of the existing projects, platform/week slots and
zero-based planning-week indices. It proposes a typed expression tree. The
server validates every node and reference, compiles it to CPMpy, and checks
whether the extended model is feasible. No generated Python is executed.

Review the displayed formal interpretation, then select **Regel uebernehmen und
berechnen**. The plan is recalculated and lists the included additional rules.
An infeasible proposal cannot be applied. This model-extension workflow only
checks validity and feasibility; it does not generate MUS/MCS or explanations.
The separate query chat retains its existing explanation features.

Supported composable expressions:

- `assigned`: a project receives one of a specified set of platform/week slots.
- `week`, `utility`, `int`: planning-week index, suitability, integer constant.
- `count`, `sum`: assignment counts and sums of integer expressions.
- `eq`, `ne`, `lt`, `le`, `gt`, `ge`: comparisons of integer expressions.
- `and`, `or`, `not`, `implies`: logical combinations (OR is inclusive).
- `forall`, `exists`: quantified conditions over an explicit project set, with
  `$project` referring to the project bound in the body.

Examples:

- "Wenn DigitalCar den Pruefstand in KW 12 nutzt, muss Battery Validation vorher stattfinden."
- "DigitalCar und ADAS Integration duerfen nicht in derselben Woche stattfinden."
- "Alle Projekte muessen mindestens Eignung 7 erhalten."
- "Hoechstens zwei Projekte duerfen den Pruefstand im Planungshorizont nutzen."

The scope is conditions over existing model concepts. Every project occupies
one slot lasting one week; the model has no independent task durations,
employees, budgets or user-defined variables. Requests requiring missing
concepts must be clarified or rejected. Feasibility does not prove that the
language model understood the user's intent; review the interpretation before
applying it. Expression depth is limited to 10, expansion to 1000 visited nodes,
and the scenario to 50 additional rules. Previous simple rule formats remain
supported for existing scenarios.

Rules apply to solving, drag-and-drop, counterfactuals and CPMpy model export.
They remain in browser memory for the session; reloading resets them. Renamed
or deleted projects/slots invalidate references rather than silently remapping
them. Remove or redefine obsolete rules.

API: `POST /api/constraints/propose` takes `question` and `scenario`, returning
`rule`, `description`, `feasible` and a feasibility status. Accepted rules are
included in `scenario.custom_constraints` on subsequent solver requests:

```json
{
  "type": "expression",
  "expression": {
    "op": "lt",
    "left": {"op": "week", "project": "Battery Validation"},
    "right": {"op": "week", "project": "DigitalCar"}
  }
}
```

Temporal expressions require `week_index` on every resource slot; the web UI
supplies it together with platform name, week label and date. Numeric weeks
refer to these indices, not ISO calendar-week numbers, including across years.

### Local prompt profile

The rule editor now has a decomposition and clarification stage before expression
translation. It identifies up to six complete subconditions and their top-level
connection. The server combines translated subconditions itself, preserving
AND/OR/implication. Nested conditions can remain inside a subcondition. The
detected subconditions and final formal interpretation are displayed for review.

Ambiguous requests return `status: needs_clarification` with a `question` and
optional `options`, not a rule or an error response. Answer in the rule editor
using a suggested option or free text. The next request retains the original
`question` and scenario and adds `clarifications: [{question, answer}]`. Up to
six answers are supported. Changing the original input or scenario requires a
fresh check; an old proposal cannot be applied to changed inputs. No constraints
are created while clarification is pending.

Example: "Hoechstens zwei Projekte auf dem Pruefstand" first asks whether the
limit applies per week or across the planning horizon. The local 3B model can
still fail to translate a fully specified count rule; the workflow asks for
reformulation instead of applying a guessed constraint. A live conditional test
successfully produced the two subconditions and their intended implication.
The previous 7/8 and 3/4 results below concern the direct expression translator,
not a measured accuracy of this new multi-stage workflow.

The local input translator uses the versioned `constraint-v2` prompt profile:
two relevant few-shot examples, a typed recursive JSON schema, temperature 0,
seed 42 and an 8192-token context. This is prompt/inference tuning, not model
weight training. See [evaluation results and reproduction commands](evaluation/README.md)
for measured improvements and remaining semantic errors. The profile is applied
automatically by the server; no new Ollama model download is required.

### Save the CPMpy model

After calculating an allocation (including a drag-and-drop change), click
**CPMpy-Modell speichern** in the result area. The browser downloads
`socialcop-model.pickle`, a native CPMpy model of the last calculated scenario.
It includes the objective, all constraints, and manual assignment locks. An
infeasible scenario can also be exported for analysis. Edits to inputs take
effect in the export after recalculating the scenario.

Load and solve it in the project Python environment:

```python
from cpmpy import Model

model = Model.from_file("socialcop-model.pickle")
if model.solve(solver="ortools"):
    print(model.socialcop_assigned.value())
    print(model.objective_value())
print(model.socialcop_scenario)  # project/resource names and original inputs
```

Rows of `socialcop_assigned` correspond to participants and columns to resource
week slots in `socialcop_scenario`. The file stores the optimization model;
calling `solve()` computes a solution again. Only load pickle files from trusted
sources.

## Adaptive model revisions

The local workspace implements user-driven revisions of its existing allocation
model: users can change project preferences, resources and availability, fairness
objectives, minimum utility, envy freedom, locks, and declarative additional
constraints. The language assistant translates rules into the supported typed
expression language; CPMpy validates and solves the resulting model.

After computing an initial feasible plan, change the inputs and select
**Änderungen prüfen** under **Bestehendes Modell anpassen**. The new
`POST /api/model/preview` endpoint receives `baseline` and `candidate` scenarios,
rebuilds and solves both without modifying them, and returns changed fields,
metric differences, reassignments, and a `can_apply` flag. Infeasible drafts show
conflicting constraints and cannot be adopted through the preview. Feasible
drafts require explicit adoption. Editing the inputs while a preview is pending
or after it returns invalidates adoption until the inputs are checked again.

Successful calculations retain up to 20 independent editor/model snapshots in
the browser session. **Stand wiederherstellen** restores preferences, rules,
planning inputs and fairness settings and recalculates. Reloading the page clears
this history; use the CPMpy export to keep a model on disk. The ordinary calculate
button remains available for directly solving a draft, including infeasible
ones; such drafts are not added to successful model history.

This is a bounded model-revision prototype, not an importer for arbitrary CPMpy
Python models or a multi-user voting system. Model revisions rebuild the supported
model rather than updating an incremental solver in place. Comparative user
studies and rule-translation benchmarks are still needed to assess the research
claims. Preferences changed between versions alter the basis of metric comparison;
the UI flags this. Multiple optima can produce equally good, different plans.

## Tests

### Local planning workspace

Start the web interface from this directory with:

```powershell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "llama3.2:3b"
.\.venv\Scripts\python.exe -m socialcop_web.server
```

The navigation reports whether Ollama is reachable and the configured model is
installed. Rule examples use the current project names. The rule assistant shows
draft, clarification, checked proposal, and active states; a proposal becomes
active only after **Regel uebernehmen und berechnen**. Applying or removing a rule
recomputes the plan and fairness comparison.

Plans are computed without eagerly generating every counterfactual. In the
result, select a project and platform/week under **Was waere, wenn ...?** to obtain
a solver-computed alternative or MUS/MCS. These structured requests work without
Ollama; free-text questions use the LLM to recognize the request. The model and
explanations remain computed by CPMpy. **CPMpy-Modell speichern** exports the
scenario, constraints, objective, and decision variables as a CPMpy pickle.

Run the complete suite with the interpreter from the project environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Using `python -m pytest` avoids relying on a globally installed `pytest`
command. The tests cover the SocialCOP primitives, all implemented objectives,
input validation, infeasibility, conflict diagnosis, and the web solver.

### Optional Gurobi integration

CPMpy's optional Gurobi adapter can be installed with:

```powershell
.\.venv\Scripts\python.exe -m pip install "cpmpy[gurobi]"
```

The closing bracket is required. A valid Gurobi installation and license are
also necessary. The prototype defaults to the included OR-Tools backend.

## Layout

- `src/socialcop_cpmpy/social.py`: reusable fairness and welfare constraints
- `src/socialcop_cpmpy/runners.py`: solver entry points
- `src/models/`: CPMpy model categories mirroring `../src/models/`
- `src/models/table_assignment/model.py`: runnable native CPMpy example

The directory structure is ready for models to be ported incrementally. A
MiniZinc `.mzn` file cannot be executed by CPMpy; each model's variables and
constraints must be expressed in Python.
