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
The site is saved locally and has not been published.

Edit HTML for content and `assets/style.css` for appearance. Google Fonts are
optional; system font fallbacks work offline. Videos are local copies of the
existing demonstrations.
