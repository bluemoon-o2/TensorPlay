# TensorPlay Release Handbook

How versions, channels and releases work in this repository. The design
uses one version source: `version.txt` is the single version source, release notes
are compiled from the `release notes: *` PR label family, and wheels ship
through three channels.

## Channels and versioning

| Channel | Version rule | Where wheels land |
| --- | --- | --- |
| stable | `X.Y.0` from `version.txt` | PyPI (CPU) + `whl/cuXXX/` indexes on `pypi-pages` |
| release candidate | `X.Y.0rcN` (tag `vX.Y.0-rcN`) | GitHub Release prerelease only — never PyPI, never the stable indexes |
| nightly | `X.Y.0.dev<UTC date>[+cuXXX\|+cpu]` | rolling `nightly` GitHub Release + `whl/nightly/<variant>/` indexes |

- Version source of truth: `version.txt` (main currently carries an alpha
  suffix, e.g. `1.0.0a0`, like the main release). Dev builds append
  `+git<sha>` via `tools/generate_tensorplay_version.py`.
- Variant local labels follow the `binary_populate_env.sh` rule: CUDA
  wheels get `+cuXXX`, ROCm wheels get `+rocm<variant>` (e.g. `+rocm102`),
  Hygon DCU wheels get `+dtk<variant>` (e.g. `+dtk2610`),
  Linux/Windows CPU wheels get `+cpu`, macOS wheels get no suffix.
- The **ROCm** lane (AMD/HIP, ROCm 10.2) is a default part of the release and
  nightly wheel matrices, exactly like the CUDA lanes. ROCm wheels are built
  in the ROCm build container (`rocm/dev-ubuntu-24.04:10.2.0-full`), keep
  the bare `linux_*` platform tag, and land on the same GitHub Release as the
  CUDA wheels. The download-site rebuild publishes them on a ROCm pip index:
  `whl/rocm102/` for stable and `whl/nightly/rocm102/` for
  nightly.
- The **Hygon DCU** lane (`dtk2610`, multi-arch `gfx928;gfx936;gfx938`) is a
  default part of both the release and nightly wheel matrices (with 6-shard
  `sccache` prewarm). It builds on GitHub-hosted `ubuntu-24.04` runners using
  the public DTK 26.10 tarball, keeps the bare `linux_*` platform tag, and
  lands on the same GitHub Release. These GPU-less lanes validate the wheel
  with a build plus import smoke test (no hardware tests), and the index
  publishes them under `whl/dtk2610/` for stable and
  `whl/nightly/dtk2610/` for nightly.
- `cz bump` is never used; commitizen only drafts changelogs.

## Nightly (preview channel)

Nightly publication is its own pipeline, separate from the `trunk` smoke gate
and the release publisher. It runs on a daily schedule (02:30 UTC), on pushes
to the `nightly` branch, on `ciflow/nightly/*` tags, and on `workflow_dispatch`
for off-schedule builds and retries of a specific commit. `trunk` builds
smoke-test wheels (with the lighter `8.6;12.0` CUDA catalog) but never uploads
them; the complete `7.5;8.0;8.6;9.0;10.0;12.0` catalog (plus `12.0+PTX` on
nightly builds) belongs to the nightly and publish pipelines.

- A scheduled run is skipped when `main` is at the commit the previous nightly
  already attempted. The comparison is against the last run *whatever its
  conclusion* — deliberately not the last green one, since that rebuilt a red
  matrix in full every night while `main` stayed put. One attempt per commit;
  retry by hand with a dispatch.
- `prepare` computes the `X.Y.0.dev<date>` base from `version.txt`. The
  `version` input overrides it, and `build_number > 1` inserts `.post<N>`
  before `.dev<date>` (`X.Y.0.post<N>.dev<date>`, per PEP 440) so a same-day
  republish ships under a distinct, higher version.
- `define-wheel-matrix` drops every lane whose wheel for the computed version
  is already on the `nightly` release, so a retry only builds the missing
  wheels; `cpu_platforms` / `cuda_variants` / `rocm_variants` / `dcu_variants`
  narrow the matrix further.
- `cpu-build` / `cuda-build` / `rocm-build` / `dcu-build` build, test and
  upload to the rolling `nightly` release. Nightly wheels skip `.sigstore.json`
  provenance sidecars to preserve the GitHub Release asset budget (stable and
  RC releases keep them).

`wheel-index.yml` runs `prune_superseded_wheels.py --keep-days 3` serially
after `nightly`/`publish` runs (and daily at 04:23 UTC), retaining the newest
3 distinct calendar days independently per `(variant, python/platform)` group
(and only the highest same-day `.post<N>` build). It also dispatches
`bluemoon-o2/tensorplay-index` to refresh `whl/nightly/<variant>/` whenever
new wheels appear on non-draft releases.

```bash
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/cu132/ --extra-index-url https://pypi.org/simple
```

## Release candidate process

1. Make sure `docs/release-notes/vX.Y.0.md` is drafted (see below) — RCs can
   ship without it (GitHub auto-notes are used), but the stable must not.
2. Tag and push: `git tag vX.Y.0-rc1 && git push origin vX.Y.0-rc1`.
3. `publish.yml` builds the full wheel matrix on GitHub-hosted runners by
   default (with 6-shard CUDA prewarm for both Linux and Windows), creates a
   **prerelease** GitHub Release and uploads every wheel. PyPI and the stable
   indexes are untouched.
4. Iterate (`-rc2`, ...) until the release is clean.

## Stable release process

1. **Aggregate release notes** (draft, then curate by hand):
   ```bash
   python tools/collect_release_notes.py --from <prev-tag> --to HEAD --output draft.md
   uvx --from commitizen cz changelog --dry-run   # commit-type grouped draft
   ```
   Fold both drafts into `docs/release-notes/TEMPLATE.md` and commit the
   result as `docs/release-notes/vX.Y.0.md`.
2. **Set the version**: `version.txt` -> `X.Y.0` (no suffix).
3. **Tag and push**: `git tag vX.Y.0 && git push origin vX.Y.0`.
4. `publish.yml` builds the full matrix on GitHub-hosted runners by default
   (with 6-shard CUDA prewarm for both Linux and Windows), creates the release
   with `--notes-file docs/release-notes/vX.Y.0.md` (falls back to auto-notes),
   publishes CPU wheels to PyPI (trusted publishing, `pypi` environment) and
   republishes the CUDA/ROCm indexes on `pypi-pages`.
5. **Verify**: `pip install tensorplay==X.Y.0` from PyPI and each
   `whl/cuXXX/` index; check https://tensorplay.cn.
6. **Open the next cycle**: bump `version.txt` to the next `X.(Y+1).0a0`,
   close the `vX.Y.0` milestone, ensure the next milestone exists.

## Release notes mechanics

- The labeler workflow applies `release notes: *` labels from paths
  (`.github/config/labeler.yml`); adjust labels manually when a PR spans subsystems.
- Commit scopes map 1:1 to the label family (see CONTRIBUTING.md table), so
  direct pushes stay bucketable too.
- `BREAKING CHANGE:` footers are collected into the Backwards Incompatible
  Changes section by `tools/collect_release_notes.py`.
- Known regressions shipping with a release go into the Tracked Regressions
  section of the notes.

## Milestones

Milestones bucket work per release (`v1.0.0`, `v1.1.0`, ...) and carry **no
due dates**. `milestone-guard.yml` auto-assigns the milestone derived from
`version.txt` to PRs that lack one.

## Project board (set up 2026-09-15)

The board exists and is wired up; this section records the current state and
the token constraint discovered during setup.

- Board: **TensorPlay Roadmap** —
  <https://github.com/users/bluemoon-o2/projects/3>, owned by `bluemoon-o2`,
  **public**.
- Fields: `Status` (Todo / In Progress / In Review / Done), `Priority`
  (High / Medium / Low). Release tracking uses the built-in `Milestone`
  field synced from GitHub milestones; there is no separate project-level
  milestone field.
- Views: **Status board** (board by `Status`), **By milestone** (table by
  `Milestone`), **Priority** (table by `Priority`).
- Automation:
  - `add-to-project.yml` adds every new issue and PR to the board.
  - `project-status-sync.yml` keeps `Status` in sync with events (issue
    assigned/closed, PR ready for review/review requested/merged).
- `PROJECT_TOKEN` secret: a classic PAT with **only** the `project` scope.
  Fine-grained PATs cannot be used for ProjectsV2 automation — their
  permission catalog has no Projects entry, so GraphQL mutations are
  unauthorized. Rotate this token before its expiry (it is generated without
  one); when rotating, also confirm the `project` scope is the only one.

## Branch protection setup (manual, UI)

The automation token cannot read or write branch protection (REST returns
403), so configure it once under Settings → Branches → Add classic branch
protection rule for `main`:- [ ] Require a pull request before merging
  - [ ] Require approvals: 1
  - [ ] Dismiss stale pull request approvals when new commits are pushed
  - [ ] Require review from Code Owners
- [ ] Require status checks to pass before merging
  - [ ] Require branches to be up to date before merging
  - [ ] Required checks: `lint`, `pr-title` (add wheel-matrix job names from
        `trunk` as they stabilize)
- [ ] Require conversation resolution before merging
- [ ] Do not allow force pushes
- [ ] Do not allow deletions
- [ ] Include administrators

## Spam defense

- `spam-guard.yml` closes unsolicited bot PRs (allowlisted: dependabot,
  github-actions) and spam-signature PRs from first-time authors; other
  first-time PRs get `needs triage`.
- The Vercel Speed Insights drive-by (PR #1) was closed manually; the guard
  covers repeats.

## One-time repository settings (manual, UI)

The automation token lacks these permissions (403), so enable them once in
the UI:

- **Private vulnerability reporting**: Security tab → Settings → enable
  "Private vulnerability reporting" (SECURITY.md points reporters there).
- **Branch protection**: see checklist above.
- **Projects board**: see setup above.
