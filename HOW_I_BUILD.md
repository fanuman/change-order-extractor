# How I build with AI agents

I use Claude Code and Claude Cowork to build software. My rule is simple: **the agent writes, the checks decide, and I own the result.** This page describes the process, using this repository as the example.

## The loop

1. **I plan first.** I work out the feature myself: what it should do, what can go wrong, and what is out of scope.
2. **I discuss the plan with Claude.** I ask for problems and alternatives, then decide on the final implementation plan myself.
3. **The agent implements it in small steps.** It explains each change and shows the exact lines before writing them, one file at a time.
4. **Tests grow alongside the code.** Every rule gets a test, including at least one messy input.
5. **The checks run.** `make check` runs lint, formatting, strict types, tests and a schema check. It must pass before every commit.
6. **I review the diff.** If I can't explain a line, it doesn't go in.
7. **Something else reviews it too.** I use a reviewer agent with fresh context for larger changes, and I also ask other LLMs to review the code.
8. **I commit.** The commit message says what changed and why.

## What the agent is given

[`CLAUDE.md`](CLAUDE.md) holds the project's rules, so I don't repeat them in every session:

- **The output contract:** a missing field is `null`, never a guess.
- **Hard limits:** only one module may call an LLM, tests never use the network, and secrets are never read or printed.
- **Commands:** how to run, test and evaluate the project.
- **Workflow:** explain before writing, one file at a time, and verify review findings instead of applying them blindly.

## What stops bad code

| Check | What it catches |
|---|---|
| `ruff` and strict `mypy` | Careless code and type errors |
| 283 tests, with a fake LLM client | Broken behaviour |
| Schema check | Code and the published JSON Schema disagreeing |
| `make eval` | Accuracy or confidence getting worse |
| Fresh-context reviewer | Cases that neither I nor the first agent thought of |
| My own review | Code that passes the tests but is still wrong |

The evaluation replays saved LLM replies. When I change the code, any difference in the score comes from my change, not from the model answering differently.

## Two times this process caught a mistake

### A fix that passed its tests but made things worse

The pipeline read an invoice's date as a change order date, with 0.95 confidence. The fix lowered confidence for every field in a document of the wrong type. The error disappeared and the tests passed.

The evaluation showed the problem. The Brier score, where lower is better, went from **0.0665 to 0.1010**. The fix had also lowered confidence in eight fields that were correctly empty. Limiting the penalty to fields that have a value brought the score to **0.0545**.

**What I took from it:** passing tests show that the case I was looking at works. They don't show what else changed.

### Wrong answers with high confidence

After the evaluation looked good, I had a reviewer agent read the repository with no knowledge of how it was built. It found inputs that came out wrong at 0.95 confidence, including:

- "fourteen (14) calendar days" was read as a 14-day *reduction*, because brackets can mean a negative number
- a blank "Approved by: ____" line was read as approved

Each finding was reproduced before it was fixed, then covered by a test. The suite grew from 250 to 283 tests.

**What I took from it:** an evaluation only measures the cases you thought of. A reviewer that didn't write the code finds others.

## When an agent gets something wrong

I look for the cause before fixing the output:

- **Missing context:** add the rule to `CLAUDE.md`.
- **Weak check:** add a test or an evaluation case.
- **Unclear request:** rewrite the plan, then try again.

## What I'm improving next

- Run `make check` in CI for this repository, as I already do in [freightlens-mcp](https://github.com/fanuman/freightlens-mcp), so it doesn't depend on anyone remembering.
- Add the reviewer's findings to the evaluation documents. Today they are covered only by unit tests.
- Turn the review step into a reusable agent definition that I can share between projects.

## Related work

- [freightlens-mcp](https://github.com/fanuman/freightlens-mcp): an MCP server with OAuth token checks, 57 tests and CI.
- [freight-doc-intelligence](https://github.com/fanuman/freight-doc-intelligence): a LangGraph document pipeline whose CI fails if evaluation scores drop.
