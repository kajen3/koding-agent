# koding-agent website proposal

Goal: a short, polished one-page site that explains koding-agent and makes it easy to try.
Inspiration: tau (https://twotimespi.dev) and FreeHand (https://microsoft.github.io/FreeHand/).

## Positioning

- Combine tau's "learning project" angle with FreeHand's "shell only" angle.
- Headline (draft): *"A coding agent with one tool: the shell. Built from scratch, readable in an hour."*
- One sentence of philosophy (draft): *"No tool schemas, no workflow, so the model decides."*
  Show the system prompt's length as proof.

## Page structure

1. **Hero:** headline, one-line pitch, the existing light/dark headline SVG.
2. **Install box:** copy button, `uvx` one-liner plus `ollama pull`. Buttons: Quick start, Read the code.
3. **The loop, drawn:** animated act → observe → decide figure (small SVG plus CSS animation).
4. **Short chapters** (3–5 sentences, one snippet, link to source each):
   1. The loop
   2. The model client (Ollama / OpenRouter)
   3. Running a command
   4. Deciding it's done
   5. Two front ends (TUI and headless `-p`)
5. **Architecture overview** (tau-style): `koding_agent.core` (XML action loop, model client,
   shell executor) and the front ends (`cli`, `console`, `banner`, `tui`) that depend on core,
   never the reverse. Say what each part does and doesn't do.
6. **"It built itself":** one or two real self-development runs as case cards
   (task, transcript excerpt, result).
7. **Safety, stated honestly:** run it in a container; planned approval / allow-list mode.
8. **Later:** small results table once evals exist; roadmap.

Skip FreeHand's paper-specific parts (abstract, citation, logos) unless results are published.

## Build and hosting

- Start with one static `website/index.html` plus assets; no framework, no build step.
- Deploy with a small GitHub Actions workflow to GitHub Pages
  (`actions/upload-pages-artifact` + `actions/deploy-pages`).
- Preview locally: `python -m http.server -d website 8000`.
- If multi-page docs are needed later, use MkDocs Material (stays in the Python toolchain).
- Optional: per-PR previews via `rossjrw/pr-preview-action` (branch-based Pages) or Netlify/Cloudflare.

## Effort

About one day: page, loop figure and 4–5 short chapters. Writing the chapter text is the main work.
Copy the structure, not the visual style.
