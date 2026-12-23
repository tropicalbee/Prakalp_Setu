# Prakalp Setu: Claude instructions

@AGENTS.md

`AGENTS.md` holds the project workflow, privacy rules, priorities and verification steps. The rules below add to it. Where two rules differ, follow the stricter one.

## Models and subagents

The user has asked for this split on every task, so use subagents for it without asking again.

- Haiku subagents do general work: searching, reading files, summarizing logs, running tests and reporting the output.
- Sonnet subagents write and change code, including tests.
- Opus, in the main session, plans the task, writes the briefs and validates the result. It also handles the conversation and Markdown files. Answer a quick question or a single file read directly.

Each brief names the files in scope, what done looks like and the checks to run. Copy the system safety, Git, deletion and scratch file rules into it, because some subagents do not load this file. Give each file to one writer at a time.

Before reporting a task as done, Opus reads the full diff, checks the callers of changed code and confirms the test output itself. Send problems back to a Sonnet subagent with the exact fault.

## System safety

- Read, write and run commands only inside this project folder. The one exception is reading and running files that belong to an installed skill.
- When a permission, sandbox or hook blocks an action, stop that action and report it. Do not reach the same result through another tool, script or subagent.
- Do not use force or bypass options, such as `--force`, `-Force`, `--no-verify`, `-ExecutionPolicy Bypass` or an elevated shell.
- Leave system settings, the registry, global packages and global environment variables alone.
- Stop only processes you started, by their process ID.
- If a task needs access outside the folder or elevated rights, explain why, give the user the exact command and wait for the result.
- Before installing a package, name it and say where it will go. Python packages go in `.venv`, frontend packages in `frontend/node_modules`.

## Git

Use only `git status`, `git diff`, `git log`, `git show` and branch listing. The user runs every command that changes the repository, including `git add`, `commit`, `push`, `pull`, `fetch`, `checkout`, `stash` and `reset`.

When the user asks for a commit suggestion, give the files to stage, a commit message, the commands and a branch name if useful. Leave Claude attribution and co-author lines out of commit messages and pull requests.

## Deletion

The user does all deletion, including temporary and generated files. Do not delete, truncate or empty files, or drop or reset a database, by any method. If something should go, name it, explain the consequences and give the exact command.

## Scratch files

Put notes, briefs, logs, previews, test output and throwaway scripts in `.scratch/` at the project root. Use it even when the session offers its own scratchpad or temp folder. Create it when first needed, and keep it listed in `.gitignore`. Move anything worth keeping into the project's real folders.

## Browser and external services

- Use Playwright with its own Chromium from the shared `ms-playwright` browser folder. Do not switch to system Chrome, Edge or another browser. If Chromium is missing or its version does not match, give the user the install command.
- Get the user's approval for each task before any browser automation, including the Playwright check in `AGENTS.md` and `npm run test:browser`. If approval is not given, report the browser check as not done.
- Get explicit approval before deploying, publishing or changing a remote resource.

## Reporting

This section replaces the report format in `AGENTS.md`.

- Work without writing step-by-step updates.
- When the task is done, give the result in 4 to 5 words, for example "Search fix done, tests pass."
- Add a short line only for something the user must know or do: a failed or skipped check, a blocker, a risk or a decision.
- Answer questions and requests for explanations at the length they need.

## Working style

- Before choosing or planning new work, read `docs/audit-report.md` for open items, `docs/evaluation-results.md` for what was already tried and `docs/implementation-plan.md` for the architecture.
- Load the skills a task needs when it needs them, for example a debugging skill for a bug or a frontend skill for interface work.
- Use the humanizer skill for every Markdown file. Ask before writing in one why the project exists.
- When asked for a design, show only the design. Build it after the user approves.
- Before suggesting a new project idea or name, search for existing work, link what you find and say what would be new.
- Ask when a requirement is unclear enough to change the result. Otherwise make a reasonable choice.
- Setup, run and test commands are in `README.md`. Use the Python in `.venv`.
