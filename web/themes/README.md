# `web/themes/` — the sources of the generated themes

A theme of the PWA is a stylesheet of `web/static/themes/<name>.css` (`THEME=<name>` on the gateway, see
`web/__init__.py:theme_asset`). A hand-written theme lives there alone. A theme whose decorations are drawn by script
keeps its source here, out of `static/` : nothing here is ever served.

| Theme | Source | Generated |
|---|---|---|
| `noel` | `noel/noel.html` : a mockup of the look (header, thread, composer), its decorations drawn by script (garland, wreath, holly, landscape, snow) · `noel/build.cjs` : exports them once as fixed SVG (`noel.html?export=1`, `window.noelAssets`) and writes the stylesheet | `web/static/themes/noel.css` |

## Build

Playwright and its Chromium, out of the repo :

```bash
mkdir -p ~/tools/playwright && cd ~/tools/playwright && npm install playwright && npx playwright install chromium
```

Then, from the root of the repo :

```bash
node web/themes/noel/build.cjs
```

The drawing is seeded : the same sources give the same stylesheet. Change the decorations in `noel.html` (the
`noelAssets` export and the functions it calls) and the rules in the template of `build.cjs`, never the generated CSS.

## See

- the mockup alone : open `noel/noel.html` in a browser (`?view=accueil|conversation`, `?icon=<url of an avatar>`) ;
- the theme in the app : the local preview of `notebooks/web/` (`preview.py --theme noel`).
