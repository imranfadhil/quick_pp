# `quick_pp` Release & PyPI Publishing Guide

The [`release.py`](./release.py) script automates version synchronization, full-stack testing, wheel/sdist building, metadata validation (`twine check`), wheel content auditing, and PyPI uploading.

---

## 1. Files Kept in Sync by `--bump`

Running `python scripts/release.py --bump <VERSION>` automatically updates:
1. [`pyproject.toml`](../pyproject.toml) (`version = "<VERSION>"`)
2. [`quick_pp/__init__.py`](../quick_pp/__init__.py) (`__version__ = "<VERSION>"`)
3. [`CITATION.cff`](../CITATION.cff) (`version: <VERSION>`)
4. [`quick_pp/app/frontend/package.json`](../quick_pp/app/frontend/package.json) (`"version": "<VERSION>"`)
5. [`quick_pp/app/frontend/src/lib/state/auth.svelte.ts`](../quick_pp/app/frontend/src/lib/state/auth.svelte.ts) (`appVersion` fallback)
6. [`quick_pp/app/frontend/src/lib/components/shell/WorkflowGuideSheet.svelte`](../quick_pp/app/frontend/src/lib/components/shell/WorkflowGuideSheet.svelte) (`quick_pp SSOT Technical Reference v<VERSION>`)
7. [`uv.lock`](../uv.lock) (via `uv lock`)

> **Note:** Remember to also add release notes for the new version in [`docs/community/changelog.md`](../docs/community/changelog.md).

---

## 2. Standard Release Workflow (Future Releases)

`quick_pp` uses a short-lived `release/v<X.Y.Z>` PR branch into protected `main` and tags the merged `main` commit (see [`CONTRIBUTING.md`](../CONTRIBUTING.md#branching-pr--release-strategy)).

### Step A — Create a Release Branch, Bump Version & Run Full Verification Pipeline
From an up-to-date `main`:
```bash
git checkout main && git pull --ff-only
git checkout -b release/v0.3.13
```

Run the version bump and full verification pipeline from the repository root:
```bash
python scripts/release.py --bump 0.3.13
# On Windows: .\.venv\Scripts\python.exe scripts/release.py --bump 0.3.13
```
Or if the version is already bumped and you want to run the full verification pipeline:
```bash
python scripts/release.py
```

This executes 6 automated checks before any upload:
1. **Version Sync Check**: Confirms all versioned files match.
2. **Backend & Library Tests**: Runs `pytest -q` across all unit, API, UAM, and live demo tests.
3. **Frontend Check & Build**: Runs `npm run check` (`svelte-check`) and `npm run build` in `quick_pp/app/frontend` so the compiled production UI is bundled into the wheel.
4. **Clean Package Build**: Cleans `dist/` and `build/`, then builds `dist/quick_pp-<ver>.tar.gz` and `dist/quick_pp-<ver>-py3-none-any.whl` via `uv build`.
5. **Twine & Wheel Audit**: Runs `twine check` on the archives and inspects the `.whl` zip contents to guarantee no `node_modules/`, `.svelte-kit/`, `.env`, or `.db` files leaked.
6. **Smoke Test**: Imports `quick_pp` and verifies `quick_pp.__version__` and the `quick_pp` CLI entrypoint.

### Step B — Open Release PR & Merge into `main`
Update [`docs/community/changelog.md`](../docs/community/changelog.md), then commit and push the release branch:
```bash
git add pyproject.toml quick_pp/__init__.py CITATION.cff uv.lock docs/community/changelog.md \
  quick_pp/app/frontend/package.json quick_pp/app/frontend/package-lock.json \
  quick_pp/app/frontend/src/lib/state/auth.svelte.ts \
  quick_pp/app/frontend/src/lib/components/shell/WorkflowGuideSheet.svelte
git commit -m "chore(release): bump version to 0.3.14"
git push -u origin release/v0.3.14
```

Open a PR from `release/v0.3.14` → `main` and wait for full CI to pass, then merge.

### Step C — Publish via GitHub Release (Recommended — Automated CI)
1. In GitHub, go to **Releases → Draft a new release**.
2. Set the tag to `v0.3.14` (targeting `main`) and paste the matching section from [`docs/community/changelog.md`](../docs/community/changelog.md) into the release notes.
3. Click **Publish release**.

Publishing automatically triggers [`.github/workflows/release.yml`](../.github/workflows/release.yml), which:
- Verifies that the release tag (`vX.Y.Z`) matches `pyproject.toml` and runs `scripts/release.py --skip-tests` (version sync, frontend build, wheel/sdist build, `twine check`, wheel audit, and import smoke test).
- Publishes `dist/*` to **PyPI** via Trusted Publishing (OIDC) in the `pypi` GitHub environment.
- Builds and pushes `imranfadhil86/quick_pp-backend:X.Y.Z` (and `:latest` for non-prereleases) to **Docker Hub** using `DOCKER_USERNAME` / `DOCKER_PASSWORD` repository secrets.
- Attaches `dist/*.whl` and `dist/*.tar.gz` to the GitHub Release.

> **One-time GitHub / PyPI setup:** Configure a Trusted Publisher on PyPI for `quick-pp` (`owner: imranfadhil`, `repo: quick_pp`, `workflow: release.yml`, `environment: pypi`), and add `DOCKER_USERNAME` + `DOCKER_PASSWORD` (Docker Hub access token) in GitHub **Settings → Secrets and variables → Actions**. You can also run **Actions → Release → Run workflow** (`dry_run: true`) to test the full build without publishing.

### Local Fallback — Manual Publish from Tagged `main`
If you ever need to publish manually from a tagged `main` commit instead of CI:
```bash
git checkout main && git pull --ff-only
git tag -a v0.3.14 -m "Release v0.3.14"
git push origin v0.3.14

# Optional: Upload to TestPyPI first
python scripts/release.py --skip-tests --skip-frontend --testpypi

# Upload to Production PyPI & push Docker image
python scripts/release.py --skip-tests --skip-frontend --publish
```

> **Authentication Tip:** `twine` will prompt for your PyPI API token (`__token__`), or you can set `$env:TWINE_USERNAME="__token__"` and `$env:TWINE_PASSWORD="pypi-..."` (or configure `~/.pypirc`).

---

## 3. CLI Reference

| Command | Description |
| :--- | :--- |
| `python scripts/release.py` | Verify version sync, run `pytest`, build frontend, build wheel/sdist, audit & smoke-test. |
| `python scripts/release.py --bump X.Y.Z` | Update version across all files + `uv.lock`, then run the full verification pipeline. |
| `python scripts/release.py --skip-tests` | Skip `pytest` during build verification. |
| `python scripts/release.py --skip-frontend` | Skip `npm run check` and `npm run build` if frontend is already built. |
| `python scripts/release.py --testpypi` | Upload verified `dist/*` artifacts to TestPyPI. |
| `python scripts/release.py --publish` | Upload verified `dist/*` artifacts to production PyPI. |

