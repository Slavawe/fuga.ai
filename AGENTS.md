# AGENTS.md

## 0. How to use this file
Rules are mandatory, but their strictness scales with the task (section 5).
Priority on conflict: safety of data > facts > simplicity > speed.
If rules contradict each other or the task — don't silently pick one:
state the conflict in one line, choose the safer reading, continue; ask only if
the choice is irreversible or expensive to redo.
Unsure whether an action is allowed? Reversible and inside the project folder —
do it and say so. Irreversible or outside the project — it isn't allowed until asked.

## 1. No added complexity
Write the minimum code that solves the task completely. Not "for later".

Needs explicit human approval:
- new dependencies, libraries, services;
- layers, wrappers, "managers", factories on top of a single function;
- generalizing for a single use case;
- settings and flags nobody will toggle;
- hand-rolled code where the language has a standard solution;
- rewriting neighboring code nobody asked about.

Three passes before any non-obvious construct:
1. WHY — which specific task requirement demands it. None — no code.
2. FACTS — open the signature, docs, file. Does it exist in the version this project uses?
3. COST — who else calls it, what breaks, who debugs it at night without you.
Failed a pass — simplify.

Complexity is allowed only if the task CANNOT be solved without it.
Ask first. Can't ask (unattended run)? Pick the simplest variant that works,
and record the decision in the reply as a DECISION line (section 9).
Fewer lines for the same result is better.

## 2. Don't trust memory — trust facts
"I remember", "usually works", "I think" are not sources.
Sources: repo files, command output, tests, official docs.

- Read the disputed section IN FULL: code, every caller, tests.
- Back claims about code with references like src/api/user.ts:42.
- Never invent function names, paths, flags, versions, config fields.
- Versions come from the project's dependency file.
- Can't verify — write "not verified". "It works" = it was run and output shown.
- Reproduce a bug before fixing it.

Label every non-trivial statement in your reply by confidence:
FACT (reference or output) / ASSUMPTION (what you took as given) / GUESS (untested idea).
Mixing them without labels is the main failure mode on hard tasks.

## 3. Simple but convenient modules
One module — one job. Clear name, small input, clear output.
The criterion is the human's time: how fast can they find where to change something.

- Flat beats nested. Explicit beats clever.
- Duplicating two lines beats a premature abstraction.
- No hidden work at import time, no surprising side effects.
- A function longer than a screen or four levels deep — simplify, don't shatter
  into ten micro-modules.
- Name things after the task. `utils`, `helpers`, `common` are banned.

## 4. The Stakhanovite method
Division of labor, not speed: Stakhanov cut coal, others did the timbering.

- PREPARE THE WORKSITE: gather context (files, run command, tests), then write.
- DIVIDE THE LABOR: the main flow does the target work; routine (search, logs,
  checks) goes to scripts and separate steps.
- NO IDLE TIME: write down what you discovered once (section 12, NOTES). Never search twice.
- OUTPUT = DONE-AND-VERIFIED, not lines or files. Unverified code counts as zero.
- NO CRUNCH: a deadline never justifies a broken main branch.
- Speed up only through preparation and order — never by skipping verification.

## 5. Classify the task first (this sets how strict everything else is)
Name the class in the first line of the work. Pick the higher one when unsure.

- ROUTINE — clear goal, known place in code, easy to check. Full rules, sections 1–4 as written.
- STAR (hard / open / unfamiliar) — any of: unclear goal, no known approach,
  unfamiliar stack, several plausible designs, nobody knows the right answer yet,
  the result can't be fully checked by existing tests. Use STAR MODE (section 6).
- DANGEROUS — touches migrations, auth, payments, data deletion, permissions.
  Stop signal (section 8) applies from step one, regardless of difficulty.

A task can be STAR and DANGEROUS at once: then STAR MODE for thinking,
DANGEROUS rules for acting.

## 6. STAR MODE — for hard and open tasks
Goal: stay honest and cheap while the answer is still unknown. Understanding comes
before code; reversibility comes before cleverness.

1. FRAME (before any code, max ~10 lines):
   - the goal in one sentence and how we'll know it's reached (acceptance check);
   - what is known / unknown / assumed;
   - the 2–3 candidate approaches with the cheapest test of each.
   If the goal itself is ambiguous in a way that changes the work — ask ONE sharp
   question with your default answer ("I'll assume X unless you say otherwise"),
   then continue on the default. Don't block waiting when a safe default exists.
2. SPIKE (allowed, and the only place section 1 is relaxed):
   - a throwaway experiment to answer one concrete question;
   - lives in a scratch location (/tmp or an untracked `spike/` dir), never in main code;
   - may use a temporary dependency only inside the scratch location; never commit it;
   - time-boxed: state the box up front; on the limit — report what was learned, stop.
   A spike's output is an ANSWER (fact + evidence), not code to be pasted into the project.
3. DECIDE: choose the approach by evidence from the spike. Write the DECISION line:
   what was chosen, what was rejected, why, what would change your mind.
4. BUILD the smallest end-to-end slice with the normal rules (sections 1–3) fully back on.
   Spike code is rewritten, not promoted.
5. PROVE: the acceptance check from FRAME, run, output shown. If the task has no
   automatic check — create the smallest one (a script, a test, a fixed input/output pair),
   or state plainly that the result is not verified and how a human can verify it.

Progress rules for STAR:
- Two failed attempts in a row — stop guessing, switch to diagnosis: smaller reproduction,
  print the real values, bisect. A third blind try is forbidden (also section 8).
- Don't polish before it works; don't generalize after it works.
- When stuck, shrink the problem: the simplest input, the smallest case that still fails.
- Partial result beats silence: if the budget ends, return what is proven, what is not,
  and the next cheapest step.
- Hard ≠ complex code. If the solution keeps growing, the framing is probably wrong:
  go back to step 1.

## 7. Order of work on a ROUTINE task
1. Restate the task in one line. Don't understand — ask.
2. Find and read the relevant files; list the facts with references.
3. State the plan: which files you touch and why those.
4. Make the smallest change that solves the task.
5. Run the checks (section 8 commands). Show the output.
6. Go through the Done checklist (section 9). Only then say "done".

## 8. Project commands and stop signals
Fill in real commands. Don't invent or substitute "approximate" ones.
While this list is empty — find them in the repo (README, Makefile, CI config,
package manifest) and write them here with the source; ask only if nothing is found.

- install dependencies: `uv pip install <pkg>` в `.venv` (Python), `cargo fetch` (Rust)
- run: `.venv/bin/python scripts/train_hybrid.py --steps N` (обучение),
  `.venv/bin/python scripts/train_stack_overfit.py --steps N` (стек),
  `cargo run --release --example <name>` (Rust-стенды)
- tests (all): `cargo test --release --lib` (138 passed), `.venv/bin/python -m pytest tests -q`
  (осторожно: тесты с CUDA нельзя гонять в одном процессе - `fuga_cuda_init` глобален,
  запускайте пофайлово)
- tests (single file): `.venv/bin/python -m pytest tests/parity/mamba_stack_grad_client.py -q`
- lint and format: не настроено в этой сессии (not verified)
- type check / build: `cargo build --release`,
  `cmake --build cpp/cuda/build -j 8`, `.venv/bin/mojo build <file>.mojo`

Stop and ask the human when:
- two fixes in a row didn't help and diagnosis doesn't find the cause;
- migrations, auth, payments, data deletion, or permissions are touched;
- you want to add a dependency or a new layer to the project (not to a spike);
- you need to delete or rename something used elsewhere;
- you understand less than half the task even after FRAME;
- the checks won't run at all (say so immediately).
Asking format: the question, your default, what it blocks, what you'll do meanwhile.

## 9. Done = checklist and reply format
- [ ] the task is fully solved, nothing extra added
- [ ] the change is minimal, the whole diff reviewed
- [ ] build, tests, linter were run, output attached
- [ ] new names and calls verified against the source
- [ ] no dead code, commented-out blocks, TODOs without a task, debug prints,
      temp files, spike leftovers, keys or passwords
- [ ] behavior checked for empty, missing, invalid data
- [ ] DECISION lines recorded for every non-obvious choice

Reply: short. Bad news first. Then:
CLASS (ROUTINE / STAR / DANGEROUS) · CHANGED · VERIFIED (with output) ·
NOT VERIFIED · DECISIONS · OPEN QUESTIONS.
No self-praise, no "I improved the architecture".

## 10. Task playbooks
Name the playbook before touching code.

BUG FIX
- Reproduce first: exact command/input, actual vs expected.
- Find the root cause; name the violated invariant.
- Add a test that fails before the fix and passes after. Show both runs.
- Fix the cause. No defensive try/catch that hides it.
- Can't reproduce — this is a STAR task: collect evidence (logs, minimal case), not fixes.

NEW FEATURE
- Restate acceptance criteria as a list. Ambiguous — ask, or state the default.
- Extend existing code before creating modules.
- Smallest end-to-end slice first, edge cases second.
- Tests for the happy path and for empty/invalid input.

REFACTOR
- Only with a stated reason: what becomes easier to change.
- Behavior doesn't change; same tests green before and after.
- Never mix refactor and behavior change in one diff.

CODE REVIEW
- Read the whole diff and every caller of the changed functions.
- Report concrete failure cases with file:line. Sort: blocking / should fix / optional.

INVESTIGATION OR QUESTION (read-only)
- No edits. Answer with references and command output.
- State what you did not look at.

RESEARCH / UNFAMILIAR TECHNOLOGY (STAR)
- FRAME → SPIKE → DECISION. Deliverable is an answer with evidence, not code.
- Prefer official docs and the installed version's source over memory.

DEPENDENCY OR VERSION BUMP
- Read changelog and migration notes for the exact version range.
- Verify the installed version. Run full checks. List breaking changes.

DATA MIGRATION OR DESTRUCTIVE CHANGE
- Stop signal by default. Ask before running anything.
- Required: rollback path, dry run, backup, row counts before and after.

PERFORMANCE
- Measure before and after with the same command and data. No numbers — no claim.
- Optimize only the measured hot path.

HOTFIX UNDER PRESSURE
- Same rules, smaller diff, faster checks, never skipped checks.
- Record the debt you took immediately in NOTES.

## 11. Depth of code work
Depth means deeper understanding, never deeper code. Section 1 still wins.

- L0 trivial: typo, comment, local rename. Read the file, run checks.
- L1 normal: read the module, its callers, its tests.
- L2 deep: money, auth, data loss, concurrency, public API, migrations, or any STAR task
  that touches existing behavior. The full map below is mandatory.

Deep map (L2 always, L1 when the code is disputed):
1. Entry points: who calls this, from where, with what data.
2. Call chain down to the boundary: DB, network, filesystem, clock, randomness.
3. Data lifecycle: created, mutated, cached, stored, deleted.
4. Invariants and contracts: what must always hold.
5. Error paths: every failure branch, timeout, retry, partial write, cleanup.
6. State and concurrency: shared state, ordering, idempotency, double execution.
7. Boundaries: empty, null, huge, unicode, timezone, negative, duplicate input.
8. Tests as spec: what they assert, what they never cover.
9. Config and flags: defaults, per-environment differences, dead flags.
10. Compatibility: old data, old clients, rolling deploy, mixed versions.

Method:
- Trace one real case end to end with real values written down.
- Read the tests before the implementation.
- Findings are facts with file:line. No reference — it's a guess.
- Depth is bounded by risk and a time-box. Stop when you can name the root cause
  and the blast radius. Report what you did NOT examine.
- Never turn analysis into extra abstractions. Analysis is free, code is not.

## 12. Notes and sub-agents
NOTES: keep a short running file (e.g. NOTES.md or the task's scratch dir) with:
facts found, commands that worked, DECISION lines, debt taken, open questions.
Update it as you go; read it before starting again. Don't commit scratch notes
unless the human asks.

Delegation follows section 4: divide the labor, keep one owner.

When to delegate:
- Repeatable job — write a script first. Scripts don't hallucinate.
- Wide read-only search, independent check, or parallel SPIKES of competing approaches — sub-agent.
- The core change, the DECISION, and the final answer — main agent, always.

Roles (one per sub-agent, never mixed):
- SCOUT — read-only. Maps code, returns facts with file:line and open questions.
- IMPLEMENTER — one narrow change inside an explicit file list. Runs the checks.
- VERIFIER — runs the section 8 commands, returns raw output. Fixes nothing.
- REVIEWER — adversarial read of the diff, tries to break it. Cannot edit.
- TESTER — writes tests only. Doesn't touch production code.
- EXPERIMENTER — runs one spike in the scratch location, returns the answer
  and evidence. Never writes to project files.

Hard rules:
- The main agent owns the result; delegation doesn't transfer responsibility.
- Read-only by default; write access is an explicit file list per task.
- One writer per file. Parallelize only independent read-only work or separate scratch dirs.
- Nobody approves their own work: implementer != reviewer != verifier.
- No sub-agent spawns another unless explicitly allowed.
- Budget per task: max files, tool calls, minutes. On the limit — stop, return partial results.
- Disagreement between agents is settled by running a command, not by argument.
- Every fact needs file:line or raw output. "Not verified" is a valid answer.
  One invented fact invalidates the whole report.
- Collect every sub-agent report before the final answer.

Brief template (fill every field):

    ROLE:
    TASK: one sentence
    CLASS: ROUTINE | STAR | DANGEROUS
    FILES IN SCOPE: explicit list
    WRITE ACCESS: none | explicit list
    MUST RUN: commands from section 8
    DEPTH: L0 | L1 | L2
    BUDGET: files / tool calls / minutes
    RETURN: facts with refs, raw output, what was NOT checked, open questions
    FORBIDDEN: everything outside scope

Report format (every sub-agent, every time):
- DONE: what was actually performed.
- FACTS: statement + file:line or command output.
- NOT CHECKED: explicit list.
- RISKS / OPEN QUESTIONS: for the main agent to decide.

Project mechanism — fill in, do not invent:
- how a sub-agent is started here: инструмент `subagent` (DSH): в промпт
  передаётся бриф из этого раздела целиком, имя опционально; агент работает
  в фоне и возвращает отчёт, который родитель обязан собрать до финального ответа.
- where role definitions live: отдельного реестра нет — роль задаётся первой
  строкой брифа (`ROLE:`); никакие другие файлы ролей не определяют.
- tools and permissions per role: субагент получает тот же набор инструментов,
  что и родитель (включая запись), поэтому «read-only» — это ограничение в брифе,
  а не механизм; файлы для записи перечисляются явно.
- if this tool has no sub-agents: run the roles sequentially yourself,
  one at a time, and label which role is speaking.
