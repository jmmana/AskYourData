# Releasing the SDKs

One workflow, [`.github/workflows/publish-sdks.yml`](../.github/workflows/publish-sdks.yml), publishes the three client SDKs with the same version and with Trusted Publishing (OIDC). No API token is stored in the repository. It reacts to `sdk-v*` tags and to a manual run; the Docker image is a separate flow (`release.yml`, `v*` tags).

| Registry | Package | Folder | Version example | Environment |
|---|---|---|---|---|
| PyPI | `askyourdata` | `sdks/python` | `0.1.0b1` | `pypi` |
| npm | `@askyourdata/client` | `sdks/typescript` | `0.1.0-beta.1` | `npm` |
| NuGet | `AskYourData` | `sdks/dotnet` | `0.1.0-beta.1` | `nuget` |

The build job fails unless the three versions agree: the npm and NuGet version must equal the PyPI one converted with `a` to `-alpha.`, `b` to `-beta.` and `rc` to `-rc.`. The .NET version lives only in `sdks/dotnet/Directory.Build.props`.

## One-time setup

### 1. GitHub

Settings, Environments: create `pypi`, `npm` and `nuget`. Add required reviewers if you want a manual gate before each publish. Under Settings, Secrets and variables, Actions, Variables, add `NUGET_USER` = your nuget.org username (the profile name, not the email).

### 2. PyPI (pending publisher, before the first upload)

pypi.org, Account settings, Publishing, "Add a new pending publisher", GitHub tab:

| Field | Value |
|---|---|
| PyPI Project Name | `askyourdata` |
| Owner | `jmmana` |
| Repository name | `AskYourData` |
| Workflow name | `publish-sdks.yml` |
| Environment name | `pypi` |

### 3. npm (after a first manual publish)

npm cannot configure a trusted publisher for a package that does not exist yet, and the `@askyourdata` scope must exist (create the organization or user scope `askyourdata` on npmjs.com first).

1. First publish by hand, once: `cd sdks/typescript && pnpm install --frozen-lockfile && pnpm run build && npm login && npm publish --access public --tag beta`.
2. npmjs.com, package `@askyourdata/client`, Settings, "Trusted Publisher", GitHub Actions:

| Field | Value |
|---|---|
| Organization or user | `jmmana` |
| Repository | `AskYourData` |
| Workflow filename | `publish-sdks.yml` |
| Environment name | `npm` |

3. Optional, recommended: on the package settings choose "Require two-factor authentication and disallow tokens". The version published by hand already exists, so bump to the next version for the first workflow-driven release.

### 4. NuGet (trusted publishing policy)

nuget.org, your username menu, "Trusted Publishing", "Create":

| Field | Value |
|---|---|
| Policy name | `AskYourData GitHub Actions` |
| Package owner | your user or organization |
| Repository owner | `jmmana` |
| Repository | `AskYourData` |
| Workflow file | `publish-sdks.yml` |
| Environment | `nuget` |

A policy for a package id that does not exist yet is active for 7 days until the first publish claims it; afterwards it is permanent. If the id `AskYourData` is not free, reserve it first (Account, "Reserve ID prefix").

## Cutting a release

1. Bump the three versions in one PR: `sdks/python/pyproject.toml` (`0.1.0b2`), `sdks/typescript/package.json` (`0.1.0-beta.2`), `sdks/dotnet/Directory.Build.props` (`0.1.0-beta.2`). Merge it to `main`.
2. Tag the merge commit with the PyPI version: `git tag sdk-v0.1.0b2 && git push origin sdk-v0.1.0b2`.
   Alternative without a tag: Actions, "Publish SDKs", Run workflow on `main`, input `0.1.0b2` (it refuses if the tag already exists).
3. The `build` job checks the ref and versions, runs every SDK's tests, builds, `twine check --strict`, `npm pack --dry-run` and `dotnet pack`. Then `publish-pypi`, `publish-npm` and `publish-nuget` run in parallel (each waits for its environment approval if you set reviewers).
4. Prereleases go to the npm dist-tag `alpha`, `beta` or `rc`; a final version goes to `latest`. NuGet and PyPI treat the version suffix as a prerelease by themselves.

Re-running after a partial failure is safe: NuGet uses `--skip-duplicate`; PyPI and npm reject an existing version, so re-run only the failed job.
