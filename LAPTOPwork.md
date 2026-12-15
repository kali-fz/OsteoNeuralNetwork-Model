# Handoff: redesign work in progress

Written 2026-09-09 on the laptop, to be picked up on the main PC. Everything
below is either committed on `redesign-2026-09-09` or is a decision already taken
and waiting to be implemented.

**Nothing has been deployed.** `osteoneuralnetwork.com` is still serving the old
build. `npm run deploy` is the owner's to run, deliberately.

---

## Where things stand

| | |
|---|---|
| Branch | `redesign-2026-09-09`, branched from `main` |
| Commit | `f2a0bfe` "Restore the fonts, cut the dead CSS, and rewrite the visitor-facing copy" |
| Deployed | **No.** Live site unchanged |
| Python tests | 565 passed, 1 skipped |
| Worker tests | 69 passed |
| ruff | clean |
| `npm run build` | passes |
| `npm run check` (wrangler dry-run) | passes |

### Picking it up

Node was installed on the laptop during this work (`v24.19.0`, npm `11.17.0`).
The main PC may not have it. If `npm` is missing:

    winget install --id OpenJS.NodeJS.LTS --silent

Then:

    git checkout redesign-2026-09-09
    npm install
    npx vite --port 4173        # hot-reloading local preview

`npm run dev` is `wrangler dev`, which needs bindings. For looking at design and
copy, `npx vite` is the one to use. The API will not answer, so the globe draws
with no markers and the three counters show "Project totals are temporarily
unavailable". That is expected locally and is not a bug.

---

## What is already done and committed

- **The webfonts load again.** `theme.css` had
  `@import url("https://fonts.googleapis.com")`, the bare origin, which answers
  404, so Inter and JetBrains Mono had never loaded and the site rendered in
  Segoe UI. Caused by a regex in `scripts/extract_theme_css.py` picking the
  `preconnect` link rather than the `css2` stylesheet.
- **`scripts/extract_theme_css.py` is deleted and `theme.css` is hand-maintained.**
  The generator could not run at all (`theme.py` imports Streamlit, which was
  removed in `c63dbc3`), and `7c174a1` had hand-edited the supposedly generated
  file, so running it would have reverted the shell width and deleted three live
  tokens. Recover with `git checkout <sha> -- scripts/extract_theme_css.py` if
  ever wanted.
- **Design.** Hero card, drop shadow and the moss background removed; header grey
  slab flattened to a rule; the cream call to action replaced with solid green
  because at button size the pale fill read as a disabled input; nine
  border-radius values collapsed to four tokens.
- **Dead CSS purged.** 63 of `theme.css`'s 104 rules and 5 of
  `components.css`'s 176 had no user left. `theme.css` went 519 lines to 243.
  Done rule by rule, because `.onnm-account-avatar` shares a rule with the live
  `.onnm-contributor-avatar`.
- **Copy rewritten** against stop-slop-v3 across the landing page, scanner,
  profile, Terms and Privacy. The stored image's pixel dimension is gone from
  every visitor-facing surface. The roadmap line no longer promises five named
  tumour subtypes.
- **The Grad-CAM card is gone from the landing page** and from `index.html`'s
  JSON-LD and noscript block. It stopped being what the site serves on
  2026-09-04.
- **Section labels are real `<h2>` elements.** Removing that card had left the
  page with an `<h1>` followed by `<h3>`s and nothing between.
- **Terms and Privacy are at version `2026-09-09`.** `TERMS_MATERIAL_SINCE` stays
  at `2026-08-30` deliberately, so **no existing account is re-prompted**. No
  obligation changed. Recorded in `compliance/TERMS_REVIEW_PACK.md` section 0.

### Verified safe for the live site

Checked in code, not assumed:

- `hasAcceptedTerms()` (`worker/lib/terms.js:118`) compares against
  `TERMS_MATERIAL_SINCE`, not `TERMS_VERSION`, so bumping the version does not
  disturb anyone.
- Geolocation is server-side in the OAuth callback (`captureCountry()` in
  `worker/index.js`) and touches nothing that changed.
- Google sign-in path untouched.
- All 104 class names referenced anywhere in source still resolve to a CSS rule,
  including dynamically built ones like `onnm-verdict-inconclusive`.

---

## Still to do

Decisions are already made on all of these. They are in the order they should be
done, because item 2 must land before anyone runs the globe generator.

### 1. Mobile, three fixes

**1a. Horizontal overflow on 360px phones.** Introduced by this redesign.
`.onnm-scan-output-copy` in `web/src/styles/components.css:334` is
`repeat(auto-fit, minmax(320px, 1fr))`. Below 900px the shell pads 24px a side,
so a 360px viewport leaves 312px and the 320px track will not fit, which scrolls
the page sideways. 375px devices escape it by 7px, which is why it was not
obvious. Replace the track with `minmax(min(320px, 100%), 1fr)`.

**1b. The mobile hero title size has never worked.** Pre-existing, present in
`HEAD` before the redesign. `.onnm-home-hero .onnm-hero-title` is specificity
(0,2,0) and the `@media (max-width: 768px)` rule `.onnm-hero-title` is (0,1,0),
so the override always loses. A 360px phone renders the title at 44px instead of
the intended 32px, which is about eight lines of heading before anything else is
visible. Scope the media-query rule to `.onnm-home-hero .onnm-hero-title` in
`web/src/styles/theme.css:187`.

**1c. Full-width call to action below 680px.** Decided. `.onnm-home-cta` is
`display: inline-flex`; add a `@media (max-width: 680px)` rule setting
`display: flex; width: 100%`, reusing the breakpoint already at
`components.css:543`. Desktop unchanged.

### 2. The globe generator, which is an armed trap

**This is the most important item here. Read it fully before touching the globe.**

#### The situation in one paragraph

`web/src/globe/globe.js` is not written by hand. It is generated from a
JavaScript string embedded inside `src/components/globe.py`, by
`scripts/extract_globe_module.py`. At some point someone fixed a bug directly in
the generated `globe.js` and committed it (`d0e1078`) without making the same
fix in `globe.py`. The two have been out of sync ever since. **The generator
still runs perfectly well**, so anyone who runs it silently overwrites the fix
and puts the bug back into the live site. Unlike the theme generator, which was
already broken and therefore harmless, this one works, which is what makes it
dangerous.

I triggered this during research, it overwrote the file, and I reverted it. The
tree is clean. But the trap is still set.

#### What the bug actually is

The globe fills a country's shape green when that country has activity. To do
that it has to decide, for each country polygon on the map, which markers belong
to it.

**The old, broken way** asked a geometry question: "does this marker's
coordinate fall inside this polygon?", using `d3.geoContains`. That sounds
reasonable and is wrong, because it answers a question about *identity* with a
test about *location*. It failed in three different ways:

- **Belgium.** Its centroid sits a fraction outside Belgium's own border at the
  map's resolution, so it landed inside France instead. The whole of France lit
  up green, including French Guiana on the other side of the Atlantic, and
  Belgium stayed grey.
- **Singapore.** Its centroid falls inside Malaysia's polygon at this
  resolution, so Singapore's activity filled Malaysia.
- **Bahrain, Malta, Mauritius, the Maldives, New Zealand and the Philippines.**
  Their centroids fall in water between islands, so they matched no polygon at
  all and filled nothing.

**The current, correct way** asks an identity question instead. Every marker
already carries `country`, the ISO 3166-1 alpha-2 code, set server-side by
`worker/lib/geo.js`. `web/src/globe/country-ids.js` maps that code to the
country's feature id in `countries-110m.json`. So the match is a dictionary
lookup on a code, and geometry never gets a vote. A country either is Belgium or
it is not.

#### Exactly what to change

The fix is to make `globe.py` emit the code that `globe.js` already contains.
Two edits, both inside the JavaScript template string in `globe.py`:

**Edit 1, add the import.** `globe.js:26` has a third import that `globe.py`
does not emit:

    import { COUNTRY_MAP_IDS } from "./country-ids.js";

It goes after the `d3-geo` and `topojson-client` imports.

**Edit 2, replace the lookup.** `src/components/globe.py:566-577` currently
emits the `geoContains` version. It must emit the code-based version instead,
which is at `web/src/globe/globe.js:152-166`. Copy that block, comment included,
since the comment explains why the code exists.

**The one thing that will trip you up:** the JavaScript in `globe.py` lives
inside a Python f-string, so **every literal `{` and `}` in the JS must be
doubled** to `{{` and `}}`. Look at the surrounding lines and match them. Getting
this wrong produces either a `KeyError` at generation time or subtly mangled
JavaScript.

**What does *not* need changing.** `_merge_country_markers` in `globe.py` does
not carry a `country` field, and that is fine. The filter runs over `MARKERS`,
the raw list from the API (`globe.js:86`), which does carry `country`. The merged
`DISPLAY_MARKERS` list (`globe.js:87`) is only used for drawing dots and
tooltips, which never need the code. I traced this specifically because the
mismatch looks alarming; the shipped code is correct.

#### How to know you got it right

    python scripts/extract_globe_module.py
    git status

**`git status` must come back clean.** If the generator reproduces the shipped
file byte for byte, the two are back in sync and the trap is disarmed. That is a
stronger check than reading the diff, and it should be added as a test so this
cannot happen a third time.

#### One more thing, while you are in there

`web/src/globe/country-ids.js` says in its own header that
`tests/globe-countries.test.mjs` "fails if the two drift apart". **That file does
not exist anywhere in the repository.** I searched. So the safety net that file
claims to have does not exist, which is part of how the drift went unnoticed.
Either write that test or correct the comment, and do not trust it in the
meantime.

`globe.py` does not import Streamlit at module scope, so the generator runs
without it and will keep running after item 3.

### 3. Streamlit: remove the dependency, keep the code

**What Streamlit's involvement actually is: none at runtime.** The serving path
is `inference/main.py` to `inference/service.py` to `community` and `onnm.*`, and
none of it imports Streamlit. The entry points that used it (`app.py`,
`review_app.py`, `src/community_ui.py`) were deleted already. It is not installed
on this laptop and all 565 tests pass without it. It is still declared in three
requirements files and a `pyproject.toml` extra pointing at a
`streamlit run app.py` that does not exist.

**What it used to do, and what already replaced it:**

| Streamlit provided | Replaced by |
|---|---|
| `inject_theme()` CSS injection | `web/src/styles/theme.css`, hand-maintained |
| `st.login` / `st.logout` / `st.user` OIDC | Worker Google OAuth in `worker/index.js`, signed cookies in `worker/lib/session.js` |
| `st.secrets` | Cloudflare Worker secrets via wrangler |
| `st.cache_resource` on a ~200 KB globe asset read | Vite bundles `countries-110m.json` at build time, so there is no runtime read to cache |
| `st.cache_resource` on the model singleton | `inference/main.py` builds `ScanService` once at import |
| `st.altair_chart` probability and ROC charts | `probabilityBars()` in `web/src/pages/scanner.js` with the `.onnm-bar-*` rules |
| `components.v1.html` iframes | globe is `web/src/globe/globe.js`; location capture is server-side `captureCountry()` |
| `st.markdown` / `caption` / `error` / `button` | the frontend's own HTML |
| `st.cache_data(ttl=900)` on GitHub stars | **nothing, and nothing needs it** — `src/github_stats.py` is imported only by its own test |

The only capability with no replacement is the GitHub stars cache. If it is ever
wanted, the Worker equivalent is the Cloudflare Cache API or a KV entry with a
TTL, which is a few lines and needs no Python.

**Remove five dependencies, not one.** They are one cluster that exists only for
Streamlit's OIDC, and `requirements.txt:31-45` says so in its own comments.
Verified by grep across the repo, excluding `.venv`:

- `streamlit>=1.42` — imported only by the six unreachable modules
- `altair>=5.0` — imported only by `src/components/charts.py`, itself unreachable
- `Authlib>=1.3.2` — **zero imports anywhere**
- `httpx>=0.27` — **zero imports anywhere**
- `itsdangerous>=2.1` — **zero imports anywhere**

Edit `requirements.txt`, `requirements-cuda.txt`, `requirements-rocm.txt`, and
the `app` extra in `pyproject.toml`. **Keep `matplotlib` and `seaborn`**, which
`src/report.py` and the training plots use and which are nothing to do with
Streamlit.

**Why it is safe.** Removing a dependency that is already absent cannot change
behaviour; it changes what CI installs. The four test files that touch these
modules keep passing for two reasons that are already true today:
`tests/test_theme_injection.py` and `tests/test_oauth_accounts.py` stub
`sys.modules["streamlit"]`, and `tests/test_globe_fallback.py` and
`tests/test_github_stats.py` import modules whose Streamlit import sits inside a
function rather than at module scope. All 565 tests stay.

**Two comments become wrong and should move with it:**
`src/onnm/inference.py:393` says the classifier "in the app it lives behind
`st.cache_resource`", and `overview.md:144` calls `theme.py` the "shared
Streamlit theme".

**The six modules stay on disk.** Deleting them is a later decision, logged below.

### 4. Name the lesion map on the homepage

Grad-CAM was never the detector. The old card labelled it "Visual explanation";
the thing that decides normal, benign or malignant is the DenseNet-121
classifier, which has not changed. What Grad-CAM was replaced by is the **lesion
map**, which is the project's own term and the value of `overlay.kind` in
`src/onnm/inference.py:104`.

Add one labelled line inside the existing "What the scanner gives you back"
section of `web/src/pages/landing.js`, reusing `.onnm-section-heading` and the
prose styles already there so it needs no new CSS:

> **Lesion map.** As well as scoring an X-ray, the scanner draws where it thinks
> the lesion is, using a part of the network that was trained on lesion outlines
> a person drew by hand.

### 5. `TODO.md` housekeeping

- Close "correct the stale claims in `overview.md` and `MODEL_CARD.md`". **There
  are no stale claims.** I counted 12 *mentions* and called them stale without
  reading them; commit `1d527a8` had already fixed both files and every mention
  correctly describes Grad-CAM as a retained fallback. The owner has said to
  leave them alone. The item just needs ticking.
- Record that `assets/hero-moss.svg` is kept deliberately, unreferenced, so a
  future cleanup does not delete it as an orphan. It is a 1440x560 decorative
  green moss texture built from SVG fractal-noise filters, `aria-hidden`, with no
  connection to radiography. It was the green smear in the old hero.
- Add an item for deleting the six Streamlit modules and their four test files
  later (that would drop 51 of 565 tests, all covering unreachable code).
- Record that `overview.md:144`'s layout table still describes a framework that
  was removed in `c63dbc3`.

---

## Ideas for after the redesign ships

Ordered by leverage. The first one is the reason the others are hard to judge.

**Tier 1: make improvement measurable.** `model_versions.json` records
`malignant_recall` 0.673 with a bootstrap 95% CI of **0.531 to 0.796**, because
the test split holds 49 malignant images. `MODEL_CARD.md:84` already concedes it:
"with 49 malignant test images, the interval is the result." The consequence is
that every idea below is currently unfalsifiable, and a change worth five points
of recall would be invisible. Add repeated grouped k-fold cross-validation
alongside the held-out split. `src/onnm/dataset.py:152` already has
`derive_groups()`, which reconstructs a surrogate patient identifier so sibling
views cannot straddle a fold, so the leakage-safe grouping already exists. Costs
GPU time, which is the cheap input here.

**Tier 2: stop discarding sensitivity already earned.** The uncertainty gate
withholds 13 of 49 malignant films as "Non-Diagnostic / Inconclusive". Served
malignant sensitivity is 0.673 against 0.939 at the threshold alone, so roughly a
quarter of the cancers the model detects are never shown. The owner reviewed this
on 2026-09-06 and left serving unchanged, which was reasonable given the option
was binary. There is a third option nobody costed: a distinct low-confidence
state that shows the lesion map and says the model is unsure, instead of showing
nothing. Two constraints, both already in `TODO.md`: `withThreshold` in
`web/src/api.js` recomputes the gate in the browser, so a three-state verdict must
ship precomputed from the server; and the rule that a gate can only ever withdraw
a positive finding, never create one, has to hold.

**Tier 3: cheap model work that reuses what exists.**

- **Multi-view consensus at inference.** `derive_groups()` is used only for
  splitting today, but BTXRD's 2826 images represent far fewer patients and
  sibling projections are already identifiable. Averaging across a patient's
  views is standard and costs no new data.
- **Copy-paste lesion augmentation**, already specced in `TODO.md` as Feature
  7.1: train split only, capped at 30% of malignant training samples,
  normal-into-normal paste controls, recalibrate afterwards.
- **The localiser fires on 19.7% of healthy films** (`lesion_normal_quiet`
  0.803). That is a cleaner optimisation target than the classifier's false
  positives, because the lesion head is trained with explicit all-zero targets on
  normals (`src/onnm/losses.py:243-246`).

External lower-limb normals are still the highest-value data work, but note the
correction already in `TODO.md`: it is aimed at sensitivity and the joint
question, not at a false-positive rate that is already inside target at 3.0% as
served.

**Tier 4: the interesting one.** The community loop has never completed a single
pass, and six to eight shared submissions are sitting in the queue.
`sync_community.py`, `daily_cycle.py` and `version_model.py` all exist and are
wired up. It is the project's central claim, and proving it once turns the site
from a demonstration into a system.

Paired with that: `model_versions.json` is already an unusual asset, recording
per version what changed and what regressed in honest prose, including the
Grad-CAM replacement and the false-positive correction that invalidated
previously published figures. Almost no public ML demo shows its own regression
history. A `/versions` route rendering that ledger reuses the existing page
pattern, needs no model work, and is the natural place to show a
community-trained version once the loop has run.

---

## Verification, in this order

1. `python scripts/extract_globe_module.py` then `git status` — **must be clean**
   once item 2 is done. This is the acceptance test for the globe fix. Until
   item 2 is done, **do not run that script**: it reverts `d0e1078` and breaks
   country attribution on the live globe.
2. `.venv/Scripts/python.exe -m pytest -q` — expect 565 passed, 1 skipped,
   roughly two minutes.
3. `.venv/Scripts/python.exe -m ruff check .`
4. `npm run test:auth` — expect 69 pass.
5. `npm run build`
6. `npm run check -- --containers-rollout=none`
7. `pip install -r requirements.txt` into a scratch virtualenv and run pytest
   again, proving the dependency removal took nothing real with it.
8. `npx vite --port 4173` and check the landing page at **360px**, 375px and
   1920px. 360px is the width that exposes item 1a, and the page must not scroll
   sideways at any of them.

Only after all of that: `npm run deploy`.
