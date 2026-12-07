# Plan: koding-agent website on GitHub Pages

Steps to build and publish the site proposed in [website.md](website.md).

## 1. Prepare the repo

- [ ] Tag a release (for example `v0.1.0`) so the site and Harness Lens can link a pinned version.
- [ ] Add a repo description, topics and the website URL in the GitHub "About" box.

## 2. Create the site

- [ ] Create `website/` with `index.html`, `style.css` and `assets/`.
- [ ] Reuse `docs/images/headline-{light,dark}.svg` and `docs/images/startup-banner.png`.
- [ ] Build the sections from `website.md`: hero, install box, loop figure, chapters,
      architecture, "it built itself", safety.
- [ ] Draw the act → observe → decide loop as an inline SVG with a small CSS animation.
- [ ] Add a copy button for the install commands (a few lines of JavaScript).
- [ ] Support light and dark mode with `prefers-color-scheme`.
- [ ] Link every chapter to the matching source file on GitHub.
- [ ] Add `website/.nojekyll` so Pages serves the files as they are.

## 3. Preview locally

```sh
python -m http.server -d website 8000   # open http://localhost:8000
```

## 4. Publish with GitHub Actions

- [ ] Add `.github/workflows/pages.yml`:

```yaml
name: pages
on:
  push:
    branches: [main]
    paths: ["website/**", ".github/workflows/pages.yml"]
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: website
      - id: deployment
        uses: actions/deploy-pages@v4
```

- [ ] In *Settings → Pages*, set "Source" to **GitHub Actions**.
- [ ] Merge to `main`; the site appears at `https://kaijennissen.github.io/koding-agent/`.

## 5. After launch

- [ ] Link the site from the README.
- [ ] Optional: custom domain (add `website/CNAME` and a DNS record).
- [ ] Optional: per-PR previews (Netlify / Cloudflare Pages, or `rossjrw/pr-preview-action`
      with branch-based Pages).
- [ ] Later: add a results table once evals exist, and a roadmap section.
- [ ] Suggest koding-agent on Harness Lens, pointing to the release tag and the site.
