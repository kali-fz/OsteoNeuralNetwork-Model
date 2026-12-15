# ONNM: Status & Backlog

Companion to `overview.md`. Checked items are verified done, not assumed.
Last audited: 2026-09-05 (the lesion head is trained, promoted and SERVING; the
sweep is finished; Grad-CAM is no longer the explanation the site shows).

**Current state:** 524 Python tests and 56 Worker tests green, repo-wide ruff clean.
The whole application is **one Cloudflare Worker live at `osteoneuralnetwork.com`**,
D1 at **schema_version 7**, with the submission review console at `/admin`, a Terms
acceptance gate in front of sign-in, and a daily retention job. The Streamlit
deployment has been removed. Model versioning is live at **v2.0.0**
(`sweep-20260904-002410-w025-20260904-150749`), release line **0.2.0**.

> **Read this first if you read nothing else.**
> The Terms gate is **built and deployed** (2026-08-29). `/api/auth/google/start`
> refuses to begin an OAuth flow without a signed acceptance cookie, `/api/scan`
> refuses an account that has not agreed, and all seven existing accounts carry
> `tos_version` NULL so they are asked on their next visit. That closes the gap
> `compliance/DPIA.md` risk rows R1, R2, R7 and R13 assumed was closed, and gives
> `compliance/ROPA.md`'s Art 6(1)(b) basis something to point at.
>
> **Two things are still owed before promoting the site widely:** the Terms wording
> has not been reviewed by anyone qualified, and nobody has walked the Google round
> trip by hand. Automated checks stop at the session boundary.
>
> Second: **Grad-CAM has been replaced and the replacement is live** (2026-09-04,
> Worker version `d61dfdf3`). The site serves a trained lesion map, not an attribution.
> Pointing game went 0.0936 to **0.7228** against a chance level of 0.0314, IoU 0.0428
> to 0.3584, and the classifier improved rather than being traded away: macro ROC-AUC
> 0.8934 to 0.9206, malignant recall 0.6327 to 0.6735. Grad-CAM is kept as a fallback
> and still scores 0.1348 on that same checkpoint, which is the evidence that the gain
> is the head and not a luckier backbone.
>
> **The sub-10% false-positive target is MET, and was met before anyone measured
> it.** Corrected 2026-09-06. Of the 269 normal test films, 44 clear the calibrated
> threshold (16.4%) but only **8 survive the uncertainty gate and are actually shown
> as a lesion — 3.0%**. Every false-positive figure this project quoted before that
> date, including in the ledger and this file, applied the threshold alone and so
> described a decision the site does not make.
>
> **The real cost is on the other side, and it is large.** The same gate withholds
> 13 of the 49 malignant films, which read "Non-Diagnostic / Inconclusive" rather
> than as a finding. Served malignant sensitivity is **0.673** against 0.939 at the
> threshold alone: roughly a quarter of the cancers this model detects are not shown
> as findings. `evaluate.py` now records both numbers per run under
> `binary_decision`, and the ledger guards the served one.
>
> The owner reviewed the trade on 2026-09-06 and chose to leave serving unchanged.
> The classifier-locator agreement gate built for this is therefore present but
> inert (`onnm.plausibility.GATE_DECIDES = False`); it cannot fire at the current
> uncertainty floor in any case, which is recorded there.
>
> BTXRD still cannot answer the *joint* question: no normal film in it is labelled
> with a specific joint, so there are no healthy ankles or hips to learn a normal
> joint from. **External lower-limb normals remain the highest-value data work** —
> but note it is now aimed at sensitivity and at the joint question specifically,
> not at a false-positive rate that is already inside target.

---

## The owner's roadmap

Transcribed from the handwritten note, 2026-08-29, using its own marks: **o** means
done, **x** means not finished. Kept in the owner's words, with a line underneath each
saying where the repository actually stands, because the two are allowed to disagree
and it is useful to see when they do.

- [x] **Complete the optimisation checks**
      *Training, calibration and test evaluation all ran for `full-20260822-041653`,
      registered as v1.0.0. The ablations `abl-ohem` and `abl-augs` never completed;
      see "Runs" below.*
- [x] **Send it off to Yasmine (push)**
- [x] **She will redesign the UI**
      *Landed. What is left of it is a polish pass, listed under "Design and frontend"
      in the backlog rather than as redesign work.*
- [x] **She will also have to add geolocation from her side (make her a prompt)**
      *Sign-up country is recorded during the OAuth callback and the landing globe
      draws country-level activity from the Worker API.*
- [x] **GRC / legal: a requirement to sign up, and stored as legal proof**
      *The Terms gate is deployed and acceptance is stored per account. The wording
      itself is still unreviewed, which is the blocking item below.*
- [ ] **Design the training loop** (user -> community -> ONN -> new version, e.g. v2)
      *The machinery exists (`scripts/sync_community.py`, `scripts/daily_cycle.py`,
      `scripts/version_model.py` with guarded promotion). What has never happened is a
      single pass through it end to end with real submissions, and no v2 has been cut.
      Six shared submissions are sitting in the queue waiting for it.*
- [ ] **Test with a small group of trusted, mature people** *(before any promotion)*
      *Nothing here yet. Note the Google OAuth consent screen is still in testing mode,
      which caps at 100 listed users: fine for a trusted group, and a decision that has
      to be made before wider promotion.*
- [x] **Domain: OsteoNeuralNetwork.com**
      *Live and canonical; `onnm.kali-fz.workers.dev` is kept as a fallback.*
- [ ] **Promote to the max**
      *Deliberately last. It is gated on the two unfinished items above and on the
      Terms wording being reviewed.*

---

## Done

### Infrastructure
- [x] Python 3.12 `.venv`, ROCm 7.2.1 stack on RX 7900 XT (`torch 2.9.1+rocm7.2.1`)
- [x] Package layout `src/onnm/`, editable install, ruff + pytest config
- [x] YAML config system with deep-merge overrides and named profiles
- [x] **374 tests**, synthetic fixtures, no dataset required; the torch-free
      auth/storage/OOD/report/metrics subset runs without torch
- [x] CI workflow (`.github/workflows/ci.yml`): ruff lint, torch-free fast tests,
      full suite on CPU torch, gates 1–2 stay local-only (GPU/dataset)
- [x] `.env` and `.streamlit/secrets.toml` gitignored; **audited 2026-08-23: neither has
      ever been committed, and none of the 9 secret values in `.env` appears anywhere in
      git history.** The only matches are `ADMIN_EMAIL` and the D1 database id, both
      deliberately public
- [x] **D1 dumps gitignored** (`cloudflare/*.sql`, except `schema.sql` and the
      migrations). `wrangler d1 export` writes there by default, so the safe habit and
      the dangerous file come from the same command. A dump carries every user's email,
      their PBKDF2 hash, and every shared radiograph
- [x] Diagnosed the MIOpen training-BatchNorm defect; workaround `train.miopen: false`
- [x] `verify_env.py` gate 1 runs a real train-mode forward/backward
- [x] Measured VRAM/throughput across batch sizes; established 64 as the optimum
- [x] **Console output in `scripts/` is ASCII.** Windows consoles are cp1252, so an em
      dash in a `print`, or in a docstring, which argparse prints for `--help`, raised
      `UnicodeEncodeError` on the target machine. Was already latent in `ablate_tta.py`
      and `stratified_report.py`

### Data
- [x] BTXRD download + verification; class counts reproduce the paper exactly
- [x] Label derivation from one-hot indicator columns
- [x] Surrogate patient grouping; **verified zero group leakage** across all split pairs
- [x] DICOM handling: modality LUT, VOI LUT, MONOCHROME1 inversion (test-pinned)
- [x] Splits 2675 / 535 / 536, stratification holds to 0.1%
- [x] **No unmapped rows.** `verify_data.py` re-run 2026-08-23: 1879/1525/342 = 3746,
      `+0` on every class. The "5 unmapped rows" item is resolved: there are none

### Model & training
- [x] DenseNet-121, ImageNet-pretrained, 3-class head
- [x] Focal loss with tempered inverse-frequency alpha (`alpha_beta`)
- [x] `WeightedRandomSampler` + guard refusing it alongside a weighted loss
- [x] Class-asymmetric OHEM (`HardNegativeMiningLoss`) with warmup, budget cap, normalise
- [x] Aggressive augs: `RandAffine`, `RandCoarseDropout`, `RandHistogramShift`
- [x] Optional foreground cropping + guard disabling localisation scoring under it
- [x] Cosine and `ReduceLROnPlateau` schedulers; early stopping on macro ROC-AUC
- [x] Per-epoch tracking: loss, ROC-AUC, PR-AUC, sens, spec, balanced acc, F1, OHEM count
- [x] **Thermal governor**, AMD ADL via ctypes, hotspot control temp, memory ceiling

### Calibration & metrics
- [x] Temperature scaling, guarded fit (grid + ternary + LBFGS)
- [x] Dual-mode threshold search: sensitivity-floor and specificity-floor
- [x] ECE / NLL, bootstrap CIs, clinical error breakdown, macro F1
- [x] Conflicting-constraint reporting instead of silently picking one

### App
- [x] Streamlit UI: upload → verdict → confidence → Grad-CAM, DICOM/PNG/JPEG
- [x] **Production checkpoint pinning** via `reports/PRODUCTION`; throwaway runs hidden;
      stale pin fails loudly
- [x] Auto-loads `calibration.json`; falls back to newest non-throwaway run when unpinned
- [x] **Batch/folder upload** with per-file OOD rejection report and batch summary
- [x] **Per-case HTML report export** (`src/report.py`), overlay-PNG and JSON exports
- [x] **Interactive ROC threshold-sweep chart** in the sidebar
- [x] Loopback-only bind, telemetry off; medical disclaimer; calibration state surfaced
- [x] **Local accounts**: SQLite, salted PBKDF2-HMAC-SHA256 (600k iters), ToS timestamps
- [x] **De-identified upload storage** with UUID filenames and DICOM PII-strip
- [x] **GRC legal framework** (`src/legal.py`)
- [x] **OOD gate stage 1**: pre-inference radiograph validator with per-check reasons
- [x] **OOD gate stage 2**: predictive-entropy + max-prob uncertainty gating
- [x] **The app names the ONN version it is serving**, matched by file digest against
      `model_versions.json`. Run names are a local convention; the digest is what
      actually arrived, so a publish that did not take effect is visible not silent

### Community loop: three-bucket triage
- [x] Cloudflare Worker + D1, free tier only (no R2, no payment method)
- [x] **Schema v3 applied to live D1**: `triage_bucket`, `triage_reason`, `admin_bucket`,
      `admin_label` widened to include `misc`, per-bucket batch counts
- [x] **Three buckets, triaged on arrival and re-triaged on user feedback**, 
      `valid_bone` / `misc` / `contradiction`. Rule mirrored in `worker.js` and
      `community.classify_bucket`, with a test asserting the two agree
- [x] **OOD rejections are recorded, not discarded.** Previously an image the gate turned
      away left no trace, so the `misc` bucket could only ever be empty and the gate could
      only be retuned by hand
- [x] **"This really is a radiograph" dispute button**, the only witness to a false
      rejection, since inference never ran on those
- [x] **Admin pinned to one account** (`kzfhero@gmail.com`) in three places: a CHECK
      constraint on `users`, an `x-onnm-admin-user` header the Worker requires, and
      `community.is_admin` gating the UI
- [x] **`review_app.py`, the dedicated review console.** Full-width, three bucket tabs,
      base64 auto-decoded, nothing preselected. Local only, never deployed
- [x] Review gate now enforced in **four** places; a second trigger
      (`bucket_and_label_must_agree`) makes "hotdog, benign" unsayable
- [x] `scripts/sync_community.py`, claim + rebuild in one command, writing the cumulative
      `configs/controls_manifest.csv` that `base.yaml` already reads, so an approval
      reaches training with no config edit. Rebuilt rather than appended, so re-running is
      idempotent
- [x] Export writes **two** manifests, lesion rows and OOD negatives, because
      `build_records` would merge a combined file straight into the 3-class set

### Versioning & release
- [x] **`ONN.md` + `model_versions.json`**, every generation registered before anything is
      promoted; promotion is a separate guarded act. A regression is recorded as `held`,
      `reports/PRODUCTION` does not move, and the previous checkpoint keeps serving
- [x] **v1.0.0 seeded and serving**, `full-20260822-041653`, macro ROC-AUC 0.8934,
      malignant recall 0.6327, sha256 `f6b0ae7e…`
- [x] **`scripts/daily_cycle.py`**, approvals in, a guarded version out, or nothing at
      all. **Skips training entirely when no new data was approved**
- [x] **`scripts/publish_model.py`**, stages a version, refuses if the on-disk bytes no
      longer match the ledger, prints the exact secrets, and `--verify` checks a published
      URL before the deployment points at it
- [x] **Checkpoint fetch keyed on configuration, not filename.** Killed three silent
      publish bugs: a changed URL ignored when the old file existed; weights and
      calibration guarded independently (new weights at the old threshold); and
      `reports/PRODUCTION` written only when absent, which made "rename the run to force
      a re-download" *cause* a worse bug
- [x] **v1.0.0 backed up** to `G:\My Drive\ONNM-model1\` with a README, sha-verified

### Deployed and verified live
- [x] Cloudflare D1 (`onn-model`, id `961f0440-…`), Worker, both keys set
- [x] Auth boundary proved: no key → 401, app key → `/admin` → 403, admin key → 200
- [x] Streamlit Community Cloud deployed and serving
- [x] Cloudflare edge 1010 block fixed (`community.USER_AGENT`)
- [x] Google Sign-In: OIDC, provider-aware Worker, identity keyed on `sub`

### Runs
- [x] `full-20260822-041653`, trained, calibrated, test-evaluated (**current best**,
      registered as v1.0.0 and pinned as PRODUCTION)
- [x] `overnight-20260822-055132`, trained only; **regressed** to 0.8629
- [ ] `abl-ohem` / `abl-augs`, never completed. No `reports/` directory appeared in
      `MyDrive/OSTEONEURALNETWORK/`, so the Colab notebook's save-back cell never ran

---

## To do

### Blocking: nobody agrees to the Terms

**Built and deployed 2026-08-29.** Migration 0007 applied to live D1 (schema
version 7) before the deploy, all seven existing accounts carry `tos_version`
NULL and will be asked on their next visit, and `/api/auth/google/start` now
bounces to `/terms` without a valid acceptance cookie (verified live, including
against a forged cookie).

**Two things still owed before this counts as closed:**

- [ ] **GRC review of the Terms wording.** *(Yaso-cyber.)* The text was drafted
      here from the deleted Streamlit version and rewritten for the hosted
      reality. It has not been reviewed by anyone qualified, and the site should
      not be promoted widely until it has.
- [ ] **Walk the gate once as a human.** Sign in on a fresh browser, confirm the
      tick is required, confirm an existing account is asked on next visit, and
      confirm a scan works afterwards. Everything up to the session boundary is
      verified automatically; the round trip through Google is not.

- [x] **Recover and rewrite the Terms text.** `src/legal.py` was deleted in commit
      `ea1ce2e` and holds 234 lines of finished Markdown: `TERMS_OF_SERVICE` (10
      numbered sections), `PRIVACY_POLICY`, `MEDICAL_DISCLAIMER`, `COOKIE_NOTICE`.
      Recover with `git show ea1ce2e^:src/legal.py`. It was written for the Streamlit
      deployment ("stored on the Operator's machine", `*.streamlit.app`) so every
      hosting fact needs rewriting for Cloudflare, but the section skeleton and the
      liability and IP language transfer directly. Its §9 already states that material
      changes require renewed consent. Combine with the seven-item list already on the
      landing page (`web/src/pages/landing.js`, the `onnm-terms-list`).
      *(Drafted here, then reviewed by the project's GRC collaborator before it is
      relied on. Not legal advice.)*
- [x] **Add the `/terms` route.** New `web/src/pages/terms.js`; register in `ROUTES`
      and `ROUTE_TITLES` in `web/src/main.js`, and **keep it out of**
      `SIGNED_IN_ROUTES` so a signed-out visitor can reach it. The page shows the
      Terms, a tick box, and a "Continue to Google sign-in" button that stays disabled
      until ticked.
- [x] **Repoint all three sign-in links.** `signInHref()` in `web/src/main.js` is the
      choke point for two of them (the header button and the signed-out route guard),
      but **`web/src/pages/landing.js` hardcodes `/api/auth/google/start` and bypasses
      it**. That third one is the easy miss and the whole gate leaks without it.
- [x] **Make the gate real on the server.** A tick enforced only in the browser is
      decoration. `POST /api/terms/accept`; signed out it mints a short-lived signed
      cookie recording the accepted version, reusing `signSession`/`verifySession`
      from `worker/lib/session.js` exactly as the OAuth `state` and PKCE verifier
      already are. `authStart()` then refuses to begin OAuth without that cookie and
      bounces to `/?auth_error=terms_required` (add the code to `AUTH_ERRORS`).
- [x] **Persist acceptance against the account.** `authCallback()` passes the accepted
      version into `createUser` so it lands on the new row. Migration
      `cloudflare/migrations/0007_terms_acceptance.sql` following the `0006` template:
      `ALTER TABLE users ADD COLUMN tos_version TEXT;` plus bumping `schema_version`
      to `'7'`. Thread `tos_version` through `createUser` in `cloudflare/src/worker.js`
      (destructure, INSERT columns, bind list), `worker/lib/account.js`, and the
      callback in `worker/index.js`. **Migration first, deploy second.**
- [x] **Re-consent the existing accounts.** *(Owner's decision: everyone, not just new
      sign-ups.)* `/api/session` gains `terms_accepted`, derived server-side from the
      user row exactly as `is_admin` already is. A signed-in visitor without acceptance
      is routed to `/terms`; ticking posts to the same endpoint, which being
      authenticated writes straight to their row. Existing rows keep `tos_version`
      NULL, which honestly means "accepted an unrecorded version".
- [x] **Refuse scans without acceptance.** `/api/scan` and `/api/warmup` return a clear
      refusal when the acting account has not accepted. Routing alone is a UI
      convention any client can skip; this mirrors how `/api/admin/*` is guarded.
- [x] **Do not break the signed-out landing page.** It keeps full function, globe
      included. `/terms` is additive. Re-check the four surfaces afterwards: landing
      layout, globe, Google sign-in end to end, image upload returning a verdict.

### Replacing Grad-CAM: the lesion head

**DONE, 2026-09-04. The lesion map is what the site shows.** v2.0.0
(`sweep-20260904-002410-w025-20260904-150749`) is promoted and serving; v1.0.0 is
`superseded` in the ledger and stays rollback-able with `version_model.py rollback`.
Grad-CAM is retained as the fallback for any checkpoint without a head, and as the
historical baseline.

Verified before the deploy rather than assumed: the container image digest tested
locally with real authenticated `/infer` calls (returning `kind=lesion_map`, floor 0.35,
`cam_class` null) is byte-identical to the one Cloudflare is running, and the four
fragile surfaces were re-checked afterwards — landing layout, globe, Google sign-in
walked end to end through the Terms gate to `accounts.google.com`, and `/api/scan`
refusing an unauthenticated post.

**Built and merged, 2026-09-04:**

- [x] **The head itself** (`src/onnm/lesion_head.py`). A DenseNet *subclass*, not a
      wrapper, so `features.denseblock4` keeps its name and `get_cam_layer` cannot raise
      inside `RadiographClassifier.__init__` and crash-loop the single container instance.
      Off unless `model.lesion_head` is set, so v1.0.0 still loads bit-identically.
- [x] **Mask supervision** through the MONAI chain, plus `LesionSupervisionLoss`, plus
      `tests/test_lesion_mask.py` pinning binarity and co-registration.
- [x] **Serving already prefers it.** `onnm.inference` returns the head's map when the
      checkpoint has one, `overlay.kind` reaches the browser, and the caption and fade-in
      floor already switch on it. **No further app code is needed for the switch** — it
      happens the moment a lesion-head checkpoint is promoted.
- [x] **A scorer that measures the head rather than the thing it replaces**
      (`evaluate_lesion_localisation`, `compute_lesion_map`). This was the gap that would
      have wasted the whole sweep: `gradcam_report.py` scored Grad-CAM on *every*
      checkpoint, so a lesion-head run was being measured by the instrument it was built
      to replace, and a flat pointing-game column would have read as "the head does not
      work" while measuring nothing about the head at all. Both maps now go through one
      shared engine over the same films and boxes, so the two are comparable.
      The map is deliberately **not** min-max rescaled the way a CAM is: stretching a
      sigmoid would turn "0.002 everywhere, nothing here" into a full-range heatmap
      claiming a lesion on a clean film. `tests/test_lesion_localisation.py` pins that,
      and was mutation-tested — reintroducing the rescale fails it.
- [x] **The chance level, in every report.** See the Grad-CAM section below.
- [x] **The sweep table says which instrument produced each row.** `overnight_sweep.py`
      gained `map`, `chance` and `cam-pt` columns. `cam-pt` is Grad-CAM scored on the
      *same* lesion-head checkpoint: if `point` rises while `cam-pt` does not, the run
      added a second output without moving the classifier, which is not the point.

**All of it was completed on 2026-09-04:**

- [x] **Sweep run to completion** — 10 runs, `reports/sweep-20260904-002410/summary.txt`.
      Baseline (no head) plus lesion weights 0.10/0.25/0.50/1.00/2.00 at 256px, three
      384px runs and one 512px run.
- [x] **Chance baseline reported in every row** (`chance` column, ~0.031).
- [x] **Winner picked, checked on the real failure films, registered, deployed.**
      `check_test_radiographs.py` passes 4/4: the normal femur that used to attend to
      the ball-and-socket joint now reads Normal at 76.1% with no heat on the joint,
      and the osteosarcoma and both composites are outlined on the lesion.
- [x] **Latency measured before promoting** — one CPU thread, as the container runs:
      256px 962 ms, 384px 2155 ms (2.24x), 512px 3761 ms (3.91x). End-to-end `/infer`
      at 256px is ~0.8 s. The winner is 256px, so serving cost is unchanged; a 384px
      promotion would more than double it against the 5-hour monthly breaker.
- [x] **Deployed** via `npm run deploy` (full container release, image digest changed).

**Three defects were found and fixed while doing this. Do not reintroduce them:**

- [x] **`_kill_tree`, not `Popen.kill`.** `.venv/Scripts/python.exe` is a shim that
      re-execs into the Store interpreter, so killing it orphans the real process, which
      keeps its GPU context and spins. Orphans starved later steps of the GPU and cost
      most of a day.
- [x] **`train.py` hangs too when the lesion head is on**, so it is polled for
      `summary.json` like every other step. The old comment claiming it exits cleanly was
      true only for the no-head configuration it had been tested against.
- [x] **calibrate/evaluate/gradcam need the same `--override` chain as train.**
      `build_model_for_checkpoint` honours only the checkpoint's `model` block, by
      design, so `data.image_size` and the whole threshold block still come from YAML.
      Without the overrides the 384/512 runs would have been scored at 256px, and every
      run was calibrated at `sensitivity_floor 0.95` (threshold ~0.16) instead of
      production's `specificity_floor 0.80` (0.4959) — which would have shipped a far
      more trigger-happy model while every guarded metric still read as an improvement.

**A measurement trap that already caused one wrong claim. Read this before quoting any
specificity on this project:**

`evaluate` computes the normal-vs-lesion decision at the calibrated threshold — the
decision the site actually makes — and used to print it and throw it away. Three other
numbers look like it and answer different questions:

| number | what it actually measures |
|---|---|
| `metrics.per_class.normal.specificity` | argmax over three classes, ignores the threshold |
| `operating_point_from_val.specificity` | malignant-vs-rest; negatives are normal **and benign** |
| `calibration.achieved_specificity` | right decision, but on **validation**, not test |
| `binary_decision.specificity` | **the right one.** Now saved, guarded, and in the sweep table as `FP-svd` |

- [x] Saved into `metrics_test.json`, carried into the ledger as
      `normal_specificity_at_threshold`, surfaced as the `FP-svd` sweep column.
- [x] `version_model.py refresh <version>` added, because a metric introduced after a
      version is registered is missing from that row forever and `compare()` skips a
      metric absent on either side — leaving the next candidate unguarded on exactly the
      number just judged worth adding. It rewrites one version's metrics and cannot move
      what is serving.
- [x] Run-directory lookup no longer matches on prefix. `r384-w050` was matching
      `r384-w050-aug` and silently reporting its numbers, so the table printed the aug
      row twice and lost the real one. `tests/test_sweep_runner.py` pins it.

**Promotion is now guarded on six metrics**, all higher-is-better: `macro_roc_auc`,
`malignant_recall`, `misc_rejection`, `lesion_pointing_game`, `lesion_normal_quiet`,
`normal_specificity_at_threshold`. The two false-positive guards between them refuse
**all six** later sweep runs — including `r384-w050`, which wins on ROC, recall,
pointing game and IoU and would have pushed false positives from 16.4% to 20.8%. That
is the guard working, not an obstacle to route around.

### What to do next, in value order

- [ ] **External lower-limb normals (was Feature 7.2).** The single highest-value item,
      and the only one that can reach the sub-10% target. BTXRD's anatomy label is
      confounded with the class — `tibia` is 88 lesion / 0 normal, `lower limb` is
      0 lesion / 142 normal — so it contains no normal film labelled with a specific
      joint and cannot teach what a healthy joint looks like. `fetch_controls.py` never
      scrapes; it reads a directory downloaded deliberately and records licence per row.
      Candidates to licence-check, none confirmed: LERA (Stanford, lower-extremity,
      directly the failing anatomy), FracAtlas, OAI/MOST. MURA is **upper-limb only** and
      does not address this. Spec: `.github/agents/bone-cancer-dataset-researcher.agent.md`.
- [x] **Correct the stale claims in `overview.md` and `MODEL_CARD.md`.**
      *Closed 2026-12-15: there were none left.* The 12 Grad-CAM mentions counted on
      2026-09-08 were counted, not read. Commit `1d527a8` had already fixed both files,
      and every remaining mention correctly describes Grad-CAM as a retained fallback.
      The owner has said to leave them alone. Original entry kept below. Both still
      describe the explanation as Grad-CAM at chance. That became false on 2026-09-04.
      *Note added 2026-09-08:* this entry named only the two documents, and missed
      that the **website itself** was making the same false claim to visitors. The
      landing page carried a card headlined `Grad-CAM`, and `web/index.html` repeated
      it in the JSON-LD description and the `<noscript>` block. Those are fixed. Two
      places are deliberately left alone: `web/src/pages/scanner.js` keeps Grad-CAM
      wording as the fallback for an `overlay.kind` the server no longer sends, which
      is correct defensive behaviour for a cached client, and `web/src/pages/terms.js`
      still describes the heat map the old way because changing Terms text means
      bumping `TERMS_VERSION` in two files and re-consenting every account, which is
      an owner and GRC decision rather than a copy edit.
- [ ] **Feature 3: the withhold gate** (`src/onnm/plausibility.py`, not yet written).
      Classifier says lesion, locator finds nothing compact -> withhold and say why. Now
      implementable, since the locator exists. It must ship together with the
      `withThreshold` fix in `web/src/api.js`: that function deliberately recomputes the
      uncertainty gate in the browser from `class_probabilities` alone, so a
      localisation-based withhold cannot be recomputed there, and moving the threshold
      slider would resurrect a finding the server had withheld. Ship the verdict once as
      a precomputed `{withheld, reason}` and OR it in. Keep the invariant that it can
      only ever withdraw a positive finding, never create one.
- [ ] **Feature 4: the admin correction tool.** Migration `0008_review_regions.sql`
      (additive `ALTER TABLE submissions ADD COLUMN` only), `PATCH /api/admin/regions/:id`
      registered inside the existing `/api/admin/*` guard so it inherits the four-check
      auth chain and needs no new auth design, SVG overlay driven by Pointer Events (the
      owner reviews on a phone), export as LabelMe against the 256px preprocessed image
      so `load_annotation` reads it unchanged. Refuse edits once `batch_id IS NOT NULL`,
      or an exported row could be trained on twice.
- [ ] **Feature 6: automation.** Active-learning queue order, and hard-negative
      harvesting of the site's own false positives so its mistakes become training data
      with no human in the loop.

      Flip-consistency self-supervision is also listed here, but **on a weaker argument
      than was first written down.** The claim was that it trains on 1,879 normal films
      "that have no supervision today". That is wrong: normals *are* supervised by the
      lesion loss. `LesionSupervisionLoss` runs BCE on every film against an all-zero
      target and restricts Dice to lesion-bearing ones, and says so
      (`src/onnm/losses.py:243-246`) — a normal film is explicitly taught "there is no
      lesion anywhere here", which is the exact lesson the joint false positives need.
      Flip-consistency remains a reasonable equivariance regulariser (the map of a
      mirrored film should be the mirrored map) but it is an incremental one, not an
      untapped source of supervision, and should be ranked accordingly.
- [ ] **Feature 7.1: copy-paste lesion augmentation.** Train split only, capped at 30% of
      malignant training samples, normal-into-normal paste controls so a blended seam
      cannot become a malignant cue, and recalibrate afterwards.
- [ ] **Run `daily_cycle.py` end to end.** It has never completed a full pass; the eight
      queued community submissions are the test case.

### Grad-CAM: the heatmap was inverted; fixed 2026-08-23

- [x] **The CAM was inverted. Root cause found and fixed.** MONAI's `CAMBase`
      defaults `postprocessing=default_normalizer`, which maps
      `(min, max) -> (1, 0)`. Its own docstring says so: "This will flip magnitudes
      (i.e., smallest will become biggest and vice versa)." `build_cam` never
      overrode it, and `compute_cam` then min-max rescaled the already-flipped array,
      which preserves the flip rather than undoing it.

      Proven rather than inferred: against an identity-postprocessing CAM on the same
      films, correlation was **exactly -1.0000** with
      `max|shipped - (1 - correct)| = 0.0`. Every pixel was the precise inverse.

      **This explains everything the previous three entries were chasing.** Grad-CAM
      ends in a ReLU, so most of a healthy map is zero; flipping it turned that zero
      region into the "hottest evidence". The 77%-of-frame-tied-at-maximum was the zero
      region. The 68.9%-of-peaks-in-the-padding-band was padding -- zero activation,
      zero CAM, therefore "hottest" once inverted. The pointing-game 0.0000 was the peak
      landing in background by construction. It was never the target layer, and it was
      never the model.

      **Fix:** `build_cam` now passes an explicit `_identity_postprocessing` to the
      MONAI factory, leaving `compute_cam`'s min-max as the single normalisation step.
      `GradCAMpp` subclasses `GradCAM` and inherits the same default, so one change
      covers both `explain.method` values.

      **Re-scored on the pinned checkpoint**, test split, all 267 annotated films,
      `class_index=MALIGNANT_INDEX` (unchanged model, layer, training and checkpoint):

      | metric | before | after |
      |---|---:|---:|
      | pointing game | 0.0000 | **0.0936** |
      | mean IoU | 0.0237 | **0.0428** |
      | mean coverage | 0.0286 | **0.0440** |

      **The saturation is gone.** 232 of the 267 films now have
      `peak_fraction <= 0.0039` (mean 0.0010) against a degeneracy threshold of 0.05 --
      compare the old median of 77% of the frame tied at the maximum.

      **No verdict moved.** Across the 24 films common to both report runs, the maximum
      difference in `malignant_probability` was **0.000e+00** and no
      `predicted_class` changed. The heatmap is display-only: it is written at
      `inference.py:643`, returned at `:696`, and read by nothing that gates a
      decision. Every ROC-AUC, recall and specificity figure in `overview.md` stands.

      **Regression tests** in `tests/test_explainability.py` build a real model and go
      through `build_cam` -- deliberately, because the whole file was synthetic numpy
      before, which is exactly why an exactly-inverted heatmap shipped unnoticed. A
      stubbed cam object never invokes MONAI and would pass either way. Verified by
      reverting the fix: all three new tests fail, then pass again once restored.

      The pre-fix overlays are kept at
      `reports/full-20260822-041653/gradcam_test_BEFORE_polarity_fix/` for comparison.

- [ ] **Decide what `cam_degenerate` should mean now.** The flag still reports `True`,
      and it is now a false alarm. `mean_peak_fraction` is 0.1320, but that is
      **35 films (13.1%) whose malignant CAM is entirely empty** -- each scoring
      `peak_fraction = 1.0` because every pixel ties at a maximum of zero -- dragging
      up a mean whose other 232 members average 0.0010.

      An empty CAM and a saturated CAM are different facts requiring different responses,
      and the mean currently conflates them. An empty malignant CAM on a film the model
      confidently calls normal is arguably the correct output, not a defect. Options:
      report the two separately, use a median, or exclude empty maps from the statistic
      and count them alongside it.

      **Answered for the lesion map, still open for Grad-CAM (2026-09-04).**
      `evaluate_lesion_localisation` does not report `cam_degenerate` at all, because
      "is the frame tied at the maximum" is a saturation failure specific to a rescaled
      CAM and a sigmoid varies continuously enough never to trip it. It reports the two
      questions that *do* apply to a probability map instead: `n_below_threshold` and
      `mean_max_value` ("predicts nothing anywhere") and `mean_positive_fraction`
      ("predicts everywhere"). The same split would work for Grad-CAM; nobody has done it.

- [ ] **Interpret the corrected localisation honestly.** Pointing game 0.0936 is low. It
      is no longer *meaningless*, which is the change, but it is not yet evidence that
      the model localises. Establish the chance baseline before claiming anything: score
      a randomly-initialised model the same way, since a lesion box covering ~10% of the
      frame is hit ~10% of the time by accident. Until that comparison exists, the honest
      statement is "measurable, and roughly at chance".

      **The baseline is now computed, and it is still unread (2026-09-04).** Two of them,
      in fact. `chance_pointing_game` is in every report and costs nothing: it is the mean
      share of frame the lesion boxes occupy, which *is* the rate at which a peak dropped
      at random lands inside one. And `gradcam_report.py --chance-baseline` scores the
      same architecture with random weights, which catches what geometry cannot — an
      untrained network still prefers the middle of a film, and so do lesions. Neither has
      been run against the pinned v1.0.0 checkpoint, so **0.0936 still has no number
      beside it** and the honest statement above is unchanged. One run settles it.

      Also note `cam_threshold: 0.5` (`configs/base.yaml:312`) now selects a small
      concentrated region rather than a large diffuse one, so IoU is penalised for a
      tight prediction against a large ground-truth box. Re-examine the threshold as its
      own decision before reading the IoU delta as progress.

- [ ] **Check the UI attention floor.** `cam_floor` defaults to 0.25
      (`app.py:712`) and was implicitly chosen against a map whose mean was 0.747. The
      corrected mean is 0.253, so the default now hides roughly half the map. It hides
      the correct half, but the number was never chosen for this distribution.

- [ ] **Gate 4: human visual review.** `notebooks/01_data_sanity.ipynb` still has
      **0/7 code cells executed**. Nobody has looked at the preprocessed images.
      Assertions verify shape; only eyes verify content. *(Cannot be delegated, but a
      contact sheet can be generated for you to look at.)*

### Blocking: OOD gate is measurably mistuned

- [x] **Empirically measure the OOD validator on real data.** `scripts/ood_sweep.py`
      (new). Run over all **3,746** BTXRD films:

      | | |
      |---|---|
      | accepted | 3,665 |
      | **falsely rejected** | **81 (2.16%)** |
      | attributable to `histogram_entropy` | **81 of 81 (100%)** |

      The TODO previously expected "~0%". It is 2.16%, and every one of them is a single
      threshold. All 81 have entropy between **7.500 and 7.764** against a limit of 7.5.

- [ ] **Decide the entropy threshold.** Raising `MAX_HISTOGRAM_ENTROPY`:

      | threshold | false rejections |
      |---|---|
      | 7.5 (current) | 81 (2.16%) |
      | 7.6 | 31 (0.83%) |
      | 7.7 | 7 (0.19%) |
      | **7.8** | **0** |

      **Not changed, and still 7.5** (`src/onnm/ood.py:60`), confirmed 2026-08-23.

      **The radiograph side is now measured** (600-film random sample): p50 6.36,
      p99 7.54, **max 7.7636**. So the gap between the highest real radiograph and the
      8.0 that `onnm.ood` quotes for photographs is **0.236 bits, about 3% of the
      scale**.

      That reframes the decision. It is not "7.5 or 7.8": this single feature has almost
      no separating power at the top of its range, so *any* threshold there is fragile.
      **Recommendation: hold at 7.5** and treat the learned OOD detector as the real fix.

      The cost side is still unmeasured. `scripts/ood_sweep.py --negatives <folder>`
      already exists and works. It only needs a folder of non-radiograph photos, which
      this repository does not contain. The community `misc` bucket is meant to become
      that corpus, but `configs/ood_manifest.csv` does not exist yet: nothing has been
      approved into it.
- [ ] **Measure what the uncertainty gate withdraws.** How many *true* lesion calls the
      0.65 / 0.90 gates suppress on val, before trusting the defaults.

### Blocking: a disputed false rejection is silently discarded

The single highest-value signal in the community loop is being thrown away, and the UI
tells the user the opposite. Traced end to end 2026-08-23:

1. The OOD gate rejects an upload. `app.py:909` calls
   `record_rejection(..., shared=SHARE_CONSENT)`. Without the share tick the row is
   stored **with no image**, deliberate and correct; consent governs the pixels.
2. The **"This really is a radiograph" button is rendered unconditionally**
   (`app.py:924`), whether or not the user shared.
3. Its help text says **"Sends the image to a human reviewer."** That is **false** for an
   unshared row: there is no image, and no reviewer will ever see it.
4. Pressing it re-triages the row to `contradiction`, the bucket `schema.sql` calls
   "worth the most per row", because each one is a demonstrated failure of the gate.
5. `pendingReview` (`worker.js:708`) filters `shared = 1`, so the row never reaches the
   queue. `/health` filters it too (`worker.js:227`, `:239`), so it is not even counted.

**This is the same problem as the entropy threshold above.** Those disputes are precisely
the evidence that decision is waiting on: 2.16% of BTXRD films trip the gate, the users
who hit that are the only witnesses, and their testimony is being dropped on the floor.

- [ ] **A. Make the UI tell the truth** (`src/community_ui.py`,
      `render_rejection_dispute`). When the row carries no image, still record the dispute
     , it is a real signal and it counts, but say plainly that nothing was kept, so a
      reviewer cannot check it, and how to make it reviewable (tick share, re-upload).
      When shared, behaviour and wording unchanged. App-side only: no schema change, no
      Worker change, no redeploy hazard. **Ships with the next Streamlit deploy.**

- [ ] **B. Make the invisible visible** (`cloudflare/src/worker.js`, `health()`). Add one
      additive, read-only field counting disputed-but-unshared pending rows. Changes no
      existing number and does not touch the review gate; gives a running count of the
      false-rejection evidence currently being lost, which is what makes the entropy
      decision measurable over time.
      **Requires a Worker deploy, see the deployment hazard at the top of this file.
      Migration 0004 must be applied to live D1 first, or the deploy breaks the site.**

- [ ] **C. Decide: prompt for consent at dispute time?** *(not proposed, a human call.)*
      Asking "share this image so a reviewer can check?" at the moment of dispute would
      convert the highest-value signal into reviewable training data. It needs a new write
      path that attaches an image to an existing submission, which is consent-sensitive on
      a table holding medical images. That is a GRC decision, not an engineering one.

      Tests to accompany A and B: one asserting the new health count catches a disputed
      unshared row against the real schema (as `tests/test_geolocation.py` does), and one
      pinning that `pendingReview`'s `shared = 1` filter is **unchanged**. The fix must
      not smuggle imageless rows into the review queue.

### Done: gate 6

- [x] **Gate 6: overfit check, PASSES.** 30 images memorised in 3 steps, accuracy 1.0,
      final loss 0.0059, in about 8 seconds. **The pipeline learns**: labels line up with
      images, normalisation preserves the signal, gradients reach the backbone.

      It had never run here, for two stacked reasons, and both are fixed:

      1. `overfit_check.py` took no `--override`, so it loaded `base.yaml` with
         `train.miopen: true`.
      2. More seriously, **`overfit_batch` never called `configure_backend`**. `train()`
         does, with a comment saying it must happen before the first conv/BN call --
         but the gate 6 path skipped it, so `train.miopen: false` was read from the
         config and silently ignored. The gate then walked into
         `RuntimeError: miopenStatusUnknownError` on the exact hardware it exists to
         check, and MIOpen spent over an hour failing to JIT-compile that kernel before
         giving up, which looked like "training is slow" rather than "the workaround is
         not applied".

### High: resolve the regression

- [ ] **Calibrate + evaluate the overnight checkpoint.** It still has no
      `calibration.json` and no `metrics_test.json`, so "it regressed" rests on val ROC
      alone. Two commands, both quick.
- [ ] **Ablate the overnight regression** (0.863 vs 0.891 macro ROC-AUC). Configs ready:
      `configs/ablations/augs_only.yaml`, `configs/ablations/ohem_only.yaml`. **Hours of
      GPU each, not started, awaiting your go-ahead.**
- [ ] **Consider lowering OHEM penalty or raising `warmup_epochs`.** Malignant recall fell
      0.653 → 0.469 while FPs fell 65 → 37: a bias shift toward "normal", not better
      discrimination.

### High: the actual fix for false positives

- [ ] **Integrate an expanded normal-control dataset.** More normals move the whole ROC
      curve; loss tricks only slide along it. The community loop now feeds
      `configs/controls_manifest.csv` automatically, so approved normals arrive here.
      **Caveat:** `derive_groups` reconstructs patient identity from consecutive image
      ids; external images each become their own group, which is safe for splitting but
      loses leakage protection if the same patient appears twice.
- [x] **Re-test the known failure cases.** No longer blocked; done on v2.0.0.
      `scripts/check_test_radiographs.py` passes 4/4, and the normal femur that used to
      attend to the ball-and-socket joint now reads Normal at 76.1% with no heat on the
      joint at all.
- [ ] **Report test-set specificity at the 90% floor** once a checkpoint is chosen.
- [x] **`scripts/stratified_report.py` has been run** (2026-09-04), and the result is
      more useful than the table it was expected to produce. **BTXRD's anatomy label is
      perfectly confounded with the class:** normal films carry generic region labels and
      lesion films carry specific bones, so `tibia` is n_lesion 88 / n_normal **0** and
      `lower limb` is n_lesion **0** / n_normal 142. Every one of the 41 false positives
      sits in one of three generic rows.

      So the complex-joint hypothesis **cannot be tested from BTXRD at all** -- not
      because the joint columns are sparse, which they also are (`ankle-joint` = 1,
      `shoulder-joint` = 2, `knee-joint` = 7 in test), but because there are no normal
      ankles labelled as ankles anywhere in the dataset. That is the finding, and it is
      what makes external lower-limb normals the only route to the false-positive target
      rather than one option among several.

      The report still earns its place for where lesions are *missed*, and there it is
      informative: `femur` 15 of 59, `hand` 8 of 17, `hip bone` 7 of 15, `radius` 4 of 5.
- [ ] **Judge any specificity work on ROC-AUC, not on false-positive counts.** The
      OHEM run cut FPs 65 to 37 but dropped malignant recall 0.653 to 0.469 and macro
      ROC-AUC 0.891 to 0.863. It shifted the bias toward "normal" rather than learning
      better discrimination, and an argmax FP count cannot tell those two apart.
- [ ] **MURA as a source of normal controls.** 40,895 musculoskeletal radiographs
      (Stanford), normal/abnormal labels only, free for research. No tumour subtypes,
      so it is useless for the subtype work below, but it is directly the "more
      normals" intervention this section already names as the real fix. Check its
      licence terms against the manifest's `license` column before importing.

### High: predict the tumour subtype

The goal is to name the tumour, not only call it malignant. **Read the constraint
first: the dataset does not currently support the subtypes wanted.**

- [ ] **Face what BTXRD actually contains.** `data/raw/BTXRD/dataset.xlsx` is
      3,746 rows by 37 columns with one-hot indicators and **no categorical diagnosis
      column**. The malignant side has exactly two: `osteosarcoma` (297) and `other mt`
      (45). **Ewing sarcoma, chondrosarcoma, chordoma, fibrosarcoma and adamantinoma
      do not exist as labels** and are all folded into `other mt`; the config comment
      at `configs/base.yaml` already says so. Benign has seven: `osteochondroma` (754),
      `multiple osteochondromas` (263), `simple bone cyst` (206), `giant cell tumor`
      (93), `synovial osteochondroma` (51), `osteofibroma` (44), `other bt` (115).
- [ ] **Decide the achievable task.** From BTXRD alone the ceiling is osteosarcoma vs
      other-malignant with 45 in the minority class, plus the seven benign subtypes.
      That is a real deliverable and needs no new data. The named list of five rare
      malignancies needs an external dataset or re-annotation, and **no amount of
      money fixes it**, so it is a sourcing problem rather than a training one.
- [ ] **Add a subtype head.** Touch points: `configs/base.yaml` (the `labels` block
      already has correct `subtype_columns` lists), `src/onnm/dataset.py`
      (`map_labels`, and the record dict in `build_records`), `src/onnm/model.py`
      (`_replace_head`/`build_model`, currently a single head), `src/onnm/losses.py`
      (asserts `expected == cfg.model.num_classes`), `src/onnm/metrics.py` (hardcoded
      `num_classes=3` defaults and `CLASS_NAMES` indexing), `src/onnm/train.py`.
      Subtype columns currently feed `derive_groups` only, never the label.
- [ ] **Do not let a subtype head cost lesion recall.** The three-class call is what
      the product promises; a subtype guess is an extra. Gate promotion on the
      existing guarded metrics in `scripts/version_model.py`, not on subtype accuracy.

### Medium: model quality

- [ ] **Learned OOD detection to replace the heuristics.** The community loop now
      *collects* the training data for this, `configs/ood_manifest.csv` accumulates
      human-confirmed non-radiographs, but nothing consumes it yet: `onnm.ood` has no
      learned component. `onnm.ood_eval` scores the current gate so a learned one has a
      bar to beat.
      **Say this plainly to whoever is doing the reviewing:** marking an image "not a
      radiograph" and approving it changes *nothing* about the gate's behaviour today.
      There is no `paths.ood_manifest` config key, and `grep -c ood` over
      `scripts/train.py`, `src/onnm/train.py`, `dataset.py`, `losses.py` and
      `config.py` returns 0. The rows accumulate toward a future detector and improve
      the `misc_rejection` measurement in the version ledger; that is all.
      **Why it matters now:** a photograph of a person on a white background passed the
      gate and reached the review queue in August 2026. `reports/ood_sweep.json` shows
      every one of the 81 false rejections on real films came from `histogram_entropy`
      alone, and real radiographs reach a maximum of **7.7636** against the ~8.0
      expected of photographs. A 0.236-bit gap is about 3% of scale, so this feature
      has almost no separating power at the top of its range and no threshold placed
      there will be robust. Hold at 7.5 and treat a learned detector as the fix.
      **The negatives side is still unmeasured** because the repo has no folder of
      non-radiograph photos, which is exactly the gap `ood_manifest.csv` was meant to
      fill and still has not.
- [ ] **Multi-view radiograph consensus.** BTXRD has multiple views per surrogate patient
- [ ] **Run `configs/specificity_tuning.yaml`** *(hours of GPU; awaiting go-ahead)*
- [ ] **Run `scripts/ablate_tta.py`**, decide whether hflip TTA earns its 2× cost
- [ ] Backbone ablation: `resnet50`, `efficientnet_b0`, `densenet169` *(3 full runs)*
- [ ] **3D CT/MRI expansion** (long horizon), park behind a design doc

### Medium: evaluation rigour

- [x] **`scripts/stratified_report.py` has been run** (2026-09-04). It cannot confirm or
      refute the complex-joint hypothesis, because BTXRD's anatomy label is confounded
      with the class — see the fuller note under "High: the actual fix for false
      positives" above. Keep it in the cycle for the per-anatomy *miss* rates, which it
      does report usefully.

### Design and frontend

From the owner's website list, 2026-08-29. All four were marked **x**, not finished.
This is polish on top of Yasmine's redesign, not a second redesign.

- [x] **The site had been rendering in the wrong fonts since the Streamlit removal.**
      *Found and fixed 2026-09-08.* `theme.css` opened with
      `@import url("https://fonts.googleapis.com")`, the bare origin, which answers
      404, so Inter and JetBrains Mono never loaded and every visitor read the page in
      Segoe UI or Arial. The cause was a regex in `scripts/extract_theme_css.py` that
      matched the first `fonts.googleapis` href in `theme.py` and so took the
      `preconnect` rather than the `css2?family=...` stylesheet. It went unnoticed
      because the generator could not be run at all: `theme.py` imports Streamlit at
      module scope and Streamlit was removed in `c63dbc3`, so regenerating died on
      `ModuleNotFoundError`.
- [x] **The visitor-facing copy was rewritten against the owner's `stop-slop-v3`
      skill.** *Done 2026-09-09.* Covers the landing page, the scanner, the profile
      page, the Terms and the Privacy notice: sentence fragments became full
      sentences, the "and more!" enthusiasm went, one banned adverb went, and the
      three-card "what you receive" grid was replaced with prose that also admits the
      scanner sometimes withholds a finding. The stored image's pixel dimension was
      removed from every visitor-facing surface, because it is a number a reader
      cannot act on; it stays in `MODEL_CARD.md` and in the `/admin` reviewer console,
      where it is operationally useful. Rewriting the two legal documents bumped
      `TERMS_VERSION` to `2026-09-09` in both `web/src/pages/terms.js` and
      `worker/lib/terms.js`, and **`TERMS_MATERIAL_SINCE` was deliberately left at
      `2026-08-30` so nobody is re-prompted**, since no obligation changed. Recorded
      in `compliance/TERMS_REVIEW_PACK.md` §0 for the GRC reviewer to disagree with.
- [x] **`theme.css` is hand-maintained now, and the generator is gone.** Commit
      `7c174a1` had already hand-edited the supposedly generated file, so running the
      generator would have reverted `.onnm-shell` from 1600px to 1100px and deleted
      the `--cream`, `--cream-hv` and `--header-bg` tokens the site depends on. It was
      a trap rather than a tool and has been removed; recover it with
      `git checkout <sha> -- scripts/extract_theme_css.py` if it is ever wanted back.
      Nothing in CI referenced it.

- [x] **A custom favicon.** *Done in `7c174a1`, never ticked here.* `web/public/`
      carries `favicon.ico`, 16px and 32px PNGs, the 180px Apple touch icon and the
      192/512 Android icons, and `web/index.html` links all of them alongside
      `site.webmanifest`. The `data:,` blank this entry described is long gone.
- [ ] **The website title.** The tab currently reads `OsteoNeuralNetwork`. If this
      changes, change it in five places or the site will contradict itself:
      `<title>`, `og:title`, `twitter:title`, the JSON-LD `name`, and the `<h1>` in
      the `<noscript>` block, all in `web/index.html`.
- [ ] **The globe metrics.** *Needs a decision before it needs code.* Right now the
      three tiles under the globe (registered users, reviewed shared scans, countries
      represented) are real counts from the Worker, which with a handful of accounts
      makes the page look empty. The note says "globe fake metrics"; that could mean
      seed the numbers so the page looks alive, or it could mean the real ones read as
      fake and need reframing. **Do not publish invented totals**: the site claims to
      be an honest research prototype, the Terms and the privacy notice lean on that,
      and a number a visitor can catch out costs more than an empty tile. The
      defensible version keeps the counts true and changes what is counted or how it
      is labelled. Logged under "Decisions still owed by a human".
- [x] **Extend the width of the page.** *Shell widened in `7c174a1`, caps audited
      2026-09-08.* `.onnm-shell` is `max-width: 1600px`. The inner caps this entry
      warned about have been moved onto character units, so they scale with the type
      rather than pinning it: the hero title is `20ch` and the subtitle `56ch`.
- [ ] **Fix how compactly the page sits in the viewport.** *Partly addressed
      2026-09-08 and still open.* The hero was a card with a hard `min-height: 410px`
      and a `720px` title cap, so it could neither fill a wide screen nor shrink
      honestly; it is now an unboxed typographic block on character-unit caps. What
      has still not happened is anyone opening the page at 1440px and 1920px to look,
      which needs a browser rather than a stylesheet reading. The breakpoints still
      stop at `max-width: 900px` and below.
- [x] **Rewrite the description under "Test the current model and help us train the
      next one".** *Done 2026-09-08.* The first `.onnm-hero-subtitle` now says the
      project is in early development and changes often, and that what comes back is
      a research result rather than an answer.
- [x] **Say what the next big version is working towards.** *Done 2026-09-08.* The
      second `.onnm-hero-subtitle` names both items in the owner's framing, telling
      apart the five main types of bone cancer and a second model that says in words
      why the scanner decided what it did, and closes with "Neither of those is
      finished yet" so it reads as a roadmap with no date attached. The copy says
      "scanner" rather than "computer vision model", as asked. The caution recorded
      here about promising a written rationale on top of a chance-level explanation
      has weakened since it was written, because the lesion head replaced Grad-CAM on
      2026-09-04 and scores 0.7228 on the pointing game, but the sourcing problem
      behind the five subtypes is unchanged: they are absent from BTXRD entirely.

- [x] **Purge the dead CSS.** *Done 2026-09-09.* 63 of `theme.css`'s 104 rules and 5
      of `components.css`'s 176 had no user left in the markup, so they are gone: the
      legacy full-bleed hero, the `.onnm-stats` row, the `.gd-*` masthead and verdict
      card, the `.onnm-nav-*` and `.onnm-appbar-*` chrome, the Streamlit
      `[data-baseweb]` input overrides, and the media-query entries that only sized
      those. `theme.css` went from 519 lines to 243. It was done rule by rule rather
      than class by class, because `.onnm-account-avatar` shares a rule with the live
      `.onnm-contributor-avatar` and a delete by name would have taken the contributor
      cards down with it. The check that it is safe: every class appearing in a
      `class="..."` attribute or a `classList` call still resolves to at least one
      rule, asserted after the edit.
- [x] **Three mobile fixes.** *Done 2026-12-15.* (1) The scanner-output prose grid
      used a fixed `minmax(320px, 1fr)` track, which with the shell's 24px padding does
      not fit a 360px phone and scrolled the whole page sideways; it is now
      `minmax(min(320px, 100%), 1fr)`. (2) The mobile hero title size had never applied:
      the `@media (max-width: 768px)` rule was `.onnm-hero-title` (0,1,0) and lost to
      `.onnm-home-hero .onnm-hero-title` (0,2,0), so a 360px phone got 44px instead of
      32px. The media rule now uses the same selector. (3) The call to action is full
      width below 680px.
- [x] **Name the lesion map on the homepage.** *Done 2026-12-15.* A labelled
      "Lesion map." line in "What the scanner gives you back", reusing the existing
      prose styles. The DenseNet-121 classifier is still what decides the verdict;
      the lesion map is what replaced Grad-CAM as the picture.
- [ ] **The globe generator drift.** `src/components/globe.py` still emits the old
      `d3.geoContains` country lookup that `d0e1078` fixed by hand in
      `web/src/globe/globe.js`, so **do not run `scripts/extract_globe_module.py`**
      until `globe.py` is fixed. Being handled in its own pull request, separate from
      the redesign, together with a test that regenerating reproduces `globe.js` byte
      for byte. `web/src/globe/country-ids.js` claims a
      `tests/globe-countries.test.mjs` exists; it does not.

### Medium: app & delivery

- [x] **Redesign the UI** *(Yasmine's, started 2026-08-23, marked done on the
      owner's note 2026-08-29. The remaining work is the polish pass under
      "Design and frontend" above, not further redesign.)*
- [ ] **GRC review** *(yours; the Terms text drafted for the blocking section above
      needs your GRC collaborator's eyes before the site is opened to strangers)*
- [ ] **Credit the image sources on the site.** A `<details>` block added to
      `renderFooter()` in `web/src/main.js`. The existing `.onnm-legal-summaries` CSS
      styles it for free and `<details>`/`<summary>` is already the only collapsible
      pattern in the codebase, so this needs no new CSS.
      **Generate it from the manifest, do not hand-maintain it.**
      `configs/controls_manifest.csv` already carries a `license` column per row; add
      `source` and `source_url` and build the credits from those, so the page cannot
      drift from the data actually trained on.
- [ ] **Check image licences per figure, not per article.** PubMed Central's Open
      Access Subset splits three ways and only the `oa_comm` tier (CC0, CC BY) is
      broadly safe. **An open-access article can still contain figures copyrighted by
      third parties** that need separate permission, so the check is per image and the
      answer must be recorded per image.
      Note the constraint already at the top of the chain: **BTXRD is CC BY-NC-ND
      4.0**, non-commercial *and* no redistribution of derivatives "including Grad-CAM
      overlays" (`MODEL_CARD.md`). There is currently **no PMC or NLM reference
      anywhere in the repo**, so if PMC images enter the training set that provenance
      gap exists in `MODEL_CARD.md` and `README.md` independently of the UI work.
- [ ] **DICOM metadata parser enhancements**: surface anatomy/laterality/view-position
- [ ] Per-user scan deletion in the UI *(partly done 2026-08-29: a user can now
      withdraw a shared image until it is approved, from their profile page. What is
      still missing is deleting the scan record itself, and an account-level erasure
      request.)*
- [ ] Native PDF export (only if users ask)

### Low: housekeeping

- [x] **Removed the Streamlit dependency cluster.** *Done 2026-12-15.* `streamlit`,
      `altair`, `Authlib`, `httpx` and `itsdangerous` are gone from `requirements.txt`,
      `requirements-cuda.txt`, `requirements-rocm.txt` and the `app` extra in
      `pyproject.toml`. Nothing on the serving path imported any of them; the last
      three had no import anywhere. `matplotlib` and `seaborn` stay, for `src/report.py`
      and the training plots.
- [ ] **Delete the unreachable Streamlit modules, later.** `src/theme.py`,
      `src/oauth.py`, `src/github_stats.py`, `src/components/charts.py`,
      `src/components/location_capture.py`, and the Streamlit half of
      `src/components/globe.py` (which is also the globe generator's source, so settle
      the generator first). Their four test files go with them
      (`test_theme_injection.py`, `test_oauth_accounts.py`, `test_globe_fallback.py`,
      `test_github_stats.py`), which drops about 51 tests, all covering code nothing
      reaches. Kept for now so that is a deliberate decision rather than a side effect.
- [ ] **`overview.md`'s repository layout table still describes Streamlit**, which was
      removed in `c63dbc3`: `community_ui.py`, `review_app.py` and the `streamlit run`
      instructions near line 356 describe files that no longer exist. The `theme.py`
      row was corrected 2026-12-15; the rest needs a proper rewrite.
- [x] **`assets/hero-moss.svg` is kept on purpose.** It is unreferenced, so a cleanup
      will flag it as an orphan. Do not delete it. It is the 1440x560 decorative moss
      texture (SVG fractal noise, `aria-hidden`) that was the green wash behind the old
      hero, and is kept in case that look is wanted back.

- [ ] **Walk the community loop once end to end.** Sign in → upload with sharing ticked →
      review and label it in `review_app.py` → `python scripts/sync_community.py --dry-run`
      → confirm the row appears with *your* label. Six shared submissions are waiting in
      the queue
- [ ] **Rotate the credentials.** The Cloudflare API token and R2 token were pasted into a
      chat transcript, and `ONNM_COMMUNITY_KEY` / `ONNM_ADMIN_KEY` appeared in screenshots
      during setup. `.env.backup-1787434019` is a duplicate of `.env` and can be deleted
- [ ] **Decide whether to publish the OAuth consent screen.** Testing mode caps at 100
      listed users; publishing needs no Google verification for `openid`/`email`/`profile`
      but testers see an "unverified app" interstitial either way
- [ ] Delete `smoke-20260822-012828` (the app hides `smoke-*` runs regardless)
- [x] **Verified which weights are in GitHub release `v0.1.0`** (2026-08-23). Fetched and
      hashed: sha256 `f6b0ae7e...937c7c`, which **matches v1.0.0 exactly**. The live site
      has been serving `full-20260822-041653` all along, not the overnight regression.
      Re-check any future release with
      `python scripts/publish_model.py v1.0.0 --verify "<url>"` -- quote the URL, or
      PowerShell parses the angle brackets as redirection operators

---

## Decisions still owed by a human

- **~~Whether to spend the offered £10 on more data.~~ Resolved 2026-08-29: do not.**
  The owner offered £10 to expand the dataset for subtype classification. It buys
  nothing that matters here. BTXRD already ships subtype labels, so the achievable
  subtype task needs no purchase; and the five rare malignancies actually wanted
  (Ewing, chondrosarcoma, chordoma, fibrosarcoma, adamantinoma) are absent from BTXRD
  entirely, which is a **sourcing and annotation problem that money does not solve**.
  The candidate free sources are MURA for normal controls and, with per-figure licence
  checks, PMC open-access case reports. Keep the £10.
- **What the globe tiles should show.** The counts are true but small, which reads as
  an empty page. The options are to seed them (rejected here: the site's whole claim is
  that it is honest about what it is), to count something that is genuinely larger, or
  to relabel the tiles so a small number reads as early-stage rather than broken. An
  owner call, because it is about how the project presents itself.
- **The OOD entropy threshold.** 7.5 costs 2.16% false rejection; 7.8 costs none. But the
  measured gap between the highest real radiograph (7.7636) and the 8.0 quoted for
  photographs is only **0.236 bits**, so no threshold in that range is robust.
  **Recommendation: hold at 7.5**; the learned OOD detector is the real fix. The
  negatives side is still unmeasured.
- **Whether to prompt for consent when a user disputes a rejection** (item C under
  "a disputed false rejection is silently discarded"). It would turn the best signal in
  the system into reviewable data, at the cost of a new consent-sensitive write path onto
  a table of medical images.
- **Whether community data should ever reach val/test.** Currently pinned to `train`,
  which keeps every score comparable to `overview.md`. Changing it invalidates cross-run
  comparison, so it should be deliberate rather than drift.
- **Whether to publish the weights openly.** They derive from BTXRD (CC BY-NC-ND 4.0), and
  whether trained weights are a "derivative" under that licence is unsettled.
- **Operating point.** 80% specificity → 78.3% sensitivity; 90% → 67.0%. ~6 missed cancers
  per 49. A clinical policy call, not a modelling one.
- **Whether malignant-vs-benign matters at the UI level.** The app collapses both into
  "Potential Bone Lesion"; the 3-class breakdown is shown underneath.

### Resolved
- ~~**Who counts as a reviewer.**~~ One hardcoded account, enforced in the schema, the
  Worker and the UI. Revisit only if a second reviewer is ever needed.
- ~~**Where the checkpoint is hosted.**~~ GitHub Release, fetched by
  `src/checkpoint_fetch.py`, now with digest verification.
