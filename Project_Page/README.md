# Project page

A static English project site with Home, Tasks, and Algorithms entry pages.
Both Pick-and-Place and IL / Flow Matching link to `pick-and-place.html`.
The detail page contains videos, project overview, inputs, outputs, notes,
and a GitHub link. `flow-matching.html` redirects old links to the same page.

```bash
bash Project_Page/run.sh
```

Open http://127.0.0.1:8088 and stop with Ctrl+C. Use `PORT=8090` to change ports.
No build or dependency installation is required. The server binds to localhost.
Published site: https://corradozhang.github.io/Advanced-Learning-Based-Robotic-Arm-Control/

Source: `main:Project_Page/`. GitHub Pages serves the root of `gh-pages`.
After updating source, publish the matching `Project_Page` subtree to `gh-pages`.

Edit HTML for content and `assets/style.css` for appearance. Google Fonts are
optional; system font fallbacks work offline. Videos are local copies of the
existing demonstrations.
