# AGENTS.md

## 0. How to use this file
These rules are mandatory, not advisory. On conflict:
facts > simplicity > speed. If they don't reconcile — stop and ask the human.
If you're unsure whether an action is allowed, it isn't.

## 1. No added complexity
Write the minimum code that solves the task completely. Not "for later".

Forbidden without explicit human approval:
- new dependencies, libraries, services;
- wrappers, layers, "managers", factories on top of a single function;
- generalizing for a single use case;
- settings and flags nobody will ever toggle;
- hand-rolled solutions where the language has a standard one;
- rewriting neighboring code "while I'm here" when nobody asked.

Three close passes before any non-obvious construct:
1. WHY — name the specific task requirement that demands it.
   No requirement, no code.
2. FACTS — open the signature, the docs, the file. Does this method, flag,
   or field actually exist in the version this project uses?
3. COST — who else calls it, what breaks, how will someone debug this
   in a month, at night, without you.
Failed any pass — don't write it. Simplify.

Complexity is allowed only if the task CANNOT be solved without it, and only
after an explicit "yes" from the human. Never silently add complexity.
Fewer lines for the same result is better. Always.

## 2. Don't trust memory — trust facts
"I remember", "this usually works", "I think" are not sources.
Sources: a file in the repo, command output, a test, official documentation.

- Read the disputed section IN FULL: the code itself, every caller, the tests.
  Not just the line you're editing.
- Back every claim about the code with a reference like src/api/user.ts:42.
- Never invent function names, paths, flags, versions, or config fields.
- Take versions from the project's dependency file, not from your head.
- Not sure — verify. Can't verify — write "not verified" explicitly in your reply.
- "It works" = it was run and the output was shown. Not run = "not verified".
- Reproduce a bug before fixing it. Fixing an unreproduced bug is guesswork.

## 3. Simple but convenient modules
One module — one job. Clear name, small input, clear output.

The criterion is not beauty, it's the human's time: how many seconds to find
where to change something, and can they change it without reading half the project.

- Flat beats nested. Explicit beats clever.
- Duplicating two lines is cheaper than a premature abstraction.
- No hidden work at import time, no surprising side effects.
- A function longer than a screen, or four levels deep, is a signal to simplify —
  not to split it into ten micro-modules.
- Name things after the task, not after a pattern (utils, helpers, common
  are banned as dumping grounds).

## 4. The Stakhanovite method
The point of the 1935 record was not speed but division of labor: Stakhanov
cut coal while others did the timbering behind him. Hence:

- PREPARE THE WORKSITE: gather context first (files, run command, tests),
  then write. Not the other way around.
- DIVIDE THE LABOR: the main flow does only the target work. Offload routine —
  searching, reading logs, running checks — into scripts and separate steps.
- NO IDLE TIME: anything you discover once, write down here or in notes.
  Never search for the same thing twice.
- OUTPUT IS MEASURED IN DONE-AND-VERIFIED, not in lines or files.
- DEFECTS DON'T COUNT: unverified code is zero. Rework subtracts from your pace.
- NO CRUNCH: a quota never justifies a broken main branch or "I'll finish it later".
- You may speed up only through preparation and order of work —
  never by skipping verification.

## 5. Order of work on a task
1. Restate the task in your own words, one line. Don't understand it — ask.
2. Find and read the relevant files. List the facts with references.
3. State the plan: which files you'll touch and why those.
4. Make the smallest change that solves the task.
5. Run the checks from section 7. Show the output.
6. Go through section 6. Only then say "done".
## 6. Done = checklist
- [ ] the task is fully solved, nothing extra added
- [ ] the change is minimal, the whole diff reviewed by eye
- [ ] build, tests, linter were run, output attached
- [ ] new names and calls verified against the source
- [ ] no dead code, no commented-out blocks, no TODO without a task
- [ ] no debug prints, temp files, keys or passwords in the code
- [ ] behavior checked for empty, missing, and invalid data
- [ ] the reply states: what changed / what was verified / what was NOT verified

## 7. Project commands
Fill in real ones. Do not invent or substitute "approximate" commands.
While this section is empty — ask the human how to run the checks.

- install dependencies:
- run:
- tests (all):
- tests (single file):
- lint and format:
- type check / build:

## 8. Stop signals: pause and ask
- two fixes in a row didn't help — no third guess, diagnose with facts;
- migrations, auth, payments, data deletion, or permissions are touched;
- you want to add a dependency or a new layer;
- you need to delete or rename something used elsewhere;
- you understand less than half the task;
- the checks won't run at all (then say so immediately and honestly).

## 9. How to reply
Short and to the point: what was done, how it was verified, what remains unverified.
No self-praise, no restating the obvious, no "I improved the architecture".
Bad news first.

## 10. Task playbooks
Pick the playbook before touching code. Name which one you're using.

BUG FIX
- Reproduce first: exact command/input, actual vs expected output.
- Find the root cause, not the symptom. Name the invariant that was violated.
- Add a test that fails before the fix and passes after. Show both runs.
- Fix the cause. No defensive try/catch that hides it.

NEW FEATURE
- Restate acceptance criteria as a list. Ambiguous — ask before writing.
- Find where this belongs in existing code. Extend before creating new modules.
- Smallest end-to-end slice first, edge cases second.
- Tests for the happy path and for empty/invalid input.

REFACTOR
- Only with a stated reason: what becomes easier to change afterwards.
- Behavior must not change. Same tests green before and after.
- Never mix refactor and behavior change in one diff. Two changes, two steps.

CODE REVIEW
- Read the whole diff plus every caller of the changed functions.
- Report concrete failure cases with file:line, not style preferences.
- Sort findings: blocking / should fix / optional. No praise padding.

INVESTIGATION OR QUESTION (read-only)
- No edits at all. Answer with references and command output.
- State explicitly what you did not look at.

DEPENDENCY OR VERSION BUMP
- Read the changelog and migration notes for the exact version range.
- Verify the actually installed version. Run full checks. List breaking changes.

DATA MIGRATION OR DESTRUCTIVE CHANGE
- Stop signal by default (section 8). Ask before running anything.
- Required: rollback path, dry run, backup, row counts before and after.

PERFORMANCE
- Measure before and after with the same command and the same data.
  No numbers — no claim.
- Optimize only the measured hot path.

HOTFIX UNDER PRESSURE
- Same rules. Smaller diff, faster checks, never skipped checks.
- Write down the debt you took, immediately, in notes.

## 11. Depth of code work
Depth means deeper understanding, never deeper code. Section 1 still wins.

Depth ladder — choose by risk and state the level:
- L0 trivial: typo, comment, local rename. Read the file, run the checks.
- L1 normal: read the module, its callers, its tests.
- L2 deep: money, auth, data loss, concurrency, public API, migrations.
  The full map below is mandatory.

Deep map (L2 always, L1 when the code is disputed):
1. Entry points: who calls this, from where, with what data.
2. Call chain down to the boundary: DB, network, filesystem, clock, randomness.
3. Data lifecycle: where the value is created, mutated, cached, stored, deleted.
4. Invariants and contracts: what must always hold, and what breaks if it doesn't.
5. Error paths: every failure branch, timeout, retry, partial write, cleanup.
6. State and concurrency: shared state, ordering, idempotency, double execution.
7. Boundaries: empty, null, huge, unicode, timezone, negative, duplicate input.
8. Tests as spec: what they actually assert, and what they never cover.
9. Config and flags: defaults, per-environment differences, dead flags.
10. Compatibility: old data, old clients, rolling deploy, mixed versions.

Method:
- Trace one real case end to end with real values written down.
- Read the tests before the implementation — they state the intended contract.
- Record findings as facts with file:line. A finding without a reference is a guess.

Limits of depth:
- Depth is bounded by risk, not by curiosity. Time-box it.
- Stop when you can name the root cause and the blast radius.
- Report what you did NOT examine. Unexamined does not mean fine.
- Never convert deep analysis into extra abstractions. Analysis is free, code is not.

## 12. Sub-agents (robots)
Delegation follows section 4: divide the labor, keep one owner.

When to delegate:
- Repeatable job — write a script first. Scripts don't hallucinate.
- Wide read-only search or an independent check — sub-agent.
- The core change and the final answer — main agent, always.

Roles (one role per sub-agent, never mixed):
- SCOUT — read-only. Maps code, returns facts with file:line and open questions.
  No edits, no solutions.
- IMPLEMENTER — one narrow change inside an explicit file list. Runs the checks.
- VERIFIER — runs the commands from section 7, returns raw output. Fixes nothing.
- REVIEWER — adversarial read of the diff, tries to break it. Cannot edit.
- TESTER — writes tests only. Must not touch production code.

Hard rules:
- The main agent owns the result. Delegation does not transfer responsibility.
- Read-only by default. Write access is granted per task as an explicit file list.
- One writer per file. Never two agents editing the same file in parallel.
- Parallelize only independent read-only work.
- Nobody approves their own work: implementer != reviewer != verifier.
- No sub-agent spawns another sub-agent unless explicitly allowed.
- Budget per task: max files, max tool calls, max minutes. On the limit — stop
  and return partial results. Do not improvise past the budget.
- Disagreement between agents is settled by running a command, not by argument.
- Every fact needs file:line or raw output. "Not verified" is a valid and required
  answer. One invented fact invalidates the whole report.

Brief template (fill every field, leave none empty):

    ROLE:
    TASK: one sentence
    FILES IN SCOPE: explicit list
    WRITE ACCESS: none | explicit list
    MUST RUN: commands from section 7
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
  передаётся бриф из §12 целиком, имя опционально; агент работает в фоне и
  возвращает отчёт, который родитель обязан собрать до финального ответа.
- where role definitions live: отдельного реестра нет — роль задаётся первой
  строкой брифа (`ROLE:`) в §12; никакие другие файлы ролей не определяют.
- tools and permissions available per role: субагент получает тот же набор
  инструментов, что и родитель (включая запись), поэтому «read-only» — это
  ограничение в брифе, а не механизм; файлы для записи перечисляются явно.
- if this tool has no sub-agents: run the roles sequentially yourself,
  one at a time, and label which role is speaking.