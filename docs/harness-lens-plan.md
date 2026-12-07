# Plan: get koding-agent listed on Harness Lens

[Harness Lens](https://harness-hub-harness-lens.hf.space/) compares open-source coding-agent
harnesses from pinned source (commit SHA plus snapshot date): system prompt, tools, compaction,
permissions and more. Every claim links to source. It shows no stars or benchmark scores.
New harnesses are suggested through the in-app "Suggest a harness" form, which opens a
Discussion on the Space (GitHub URL required; name and notes optional).

## 1. Basics (likely blockers)

- [x] Add a license (MIT, PR #116). All 47 listed harnesses have one.
- [ ] Tag a release (for example `v0.1.0`) so curators can pin a commit.
- [ ] Add a repo description and topics (`coding-agent`, `llm`, `ollama`, `agent-harness`).

## 2. Make the design easy to cite

- [ ] Add `docs/architecture.md` covering the compared dimensions, each linked to source:
  - system prompt (where it lives, how long it is)
  - action format (XML action loop, shell as the only tool)
  - context handling and compaction
  - permissions and sandboxing (container, no command filtering)
  - front ends (`cli`, `console`, `tui`, headless `-p`) and providers (Ollama, OpenRouter)
- [ ] State a one-line unique angle in the README, for example
      "a minimal shell-only harness tuned for local models, built by itself".

## 3. Features that help in the comparison (optional)

- [ ] Approval or allow-list mode for shell commands (permissions is a compared dimension).
- [ ] A simple compaction strategy for long sessions.

## 4. Evals (nice to have)

- [ ] Small Terminal-Bench or SWE-bench Lite run with a local model, to back the local-first claim.

## 5. Submit

- [ ] Open the Space, sign in with Hugging Face, use "Suggest a harness".
- [ ] URL: `https://github.com/kaijennissen/koding-agent`, name: `koding agent`.
- [ ] Notes: the release tag to pin, the unique angle, links to `docs/architecture.md` and the website.
