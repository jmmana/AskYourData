# Releasing the SDKs

One workflow, [`.github/workflows/publish-sdks.yml`](../.github/workflows/publish-sdks.yml), publishes the three client SDKs with the same version and with Trusted Publishing (OIDC). No API token is stored in the repository. It reacts to `sdk-v*` tags and to a manual run. The Docker image is a separate flow ([`release.yml`](../.github/workflows/release.yml), `v*` tags): cutting an SDK release never publishes the image, and the other way around.

| Registry | Package | Folder | First version | Environment | Page |
|---|---|---|---|---|---|
| PyPI | `askyourdata` | [`sdks/python`](../sdks/python) | `0.1.0b1` | `pypi` | <https://pypi.org/project/askyourdata/> |
| npm | `@askyourdata/client` | [`sdks/typescript`](../sdks/typescript) | `0.1.0-beta.1` | `npm` | <https://www.npmjs.com/package/@askyourdata/client> |
| NuGet | `AskYourData` | [`sdks/dotnet`](../sdks/dotnet) | `0.1.0-beta.1` | `nuget` | <https://www.nuget.org/packages/AskYourData> |

## Contents

1. [Version rule](#version-rule)
2. [One-time setup](#one-time-setup) (GitHub, PyPI, npm, NuGet)
3. [Cutting a release](#cutting-a-release)
4. [Verifying each registry](#verifying-each-registry)
5. [Troubleshooting](#troubleshooting)

## Version rule

The three versions must agree, or the `build` job fails before anything is published. The PyPI version is the source of truth (`sdks/python/pyproject.toml`). The npm and NuGet version must equal it with the pre-release marker converted:

| PyPI (PEP 440) | npm and NuGet (SemVer) | npm dist-tag |
|---|---|---|
| `0.1.0a1` | `0.1.0-alpha.1` | `alpha` |
| `0.1.0b1` | `0.1.0-beta.1` | `beta` |
| `0.1.0rc1` | `0.1.0-rc.1` | `rc` |
| `0.1.0` | `0.1.0` | `latest` |

The rule is `a` to `-alpha.`, `b` to `-beta.` and `rc` to `-rc.`. Where each version lives:

| File | Field |
|---|---|
| `sdks/python/pyproject.toml` | `version = "0.1.0b1"` |
| `sdks/typescript/package.json` | `"version": "0.1.0-beta.1"` |
| `sdks/dotnet/Directory.Build.props` | `<Version>0.1.0-beta.1</Version>` (the only place in .NET: a `.csproj` under `sdks/dotnet/src` must not set its own `<Version>`) |

Until a stable version exists, npm points `latest` at the first beta too (`npm install @askyourdata/client` works). NuGet and PyPI treat the suffix as a prerelease by themselves, which is why the install commands carry `--prerelease` and `--pre`.

## One-time setup

Everything in this section was done once for this repository. Repeat it only for a fork or a new package id.

### 1. GitHub

Settings, Environments: create `pypi`, `npm` and `nuget`. Add required reviewers if you want a manual gate before each publish. Under Settings, Secrets and variables, Actions, Variables, add `NUGET_USER` with your nuget.org username (the profile name, not the email).

### 2. PyPI: pending publisher, then project publisher

A package that does not exist yet cannot have a normal trusted publisher, so the first upload uses a **pending publisher**.

1. pypi.org, Account settings, Publishing, "Add a new pending publisher", GitHub tab:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `askyourdata` |
   | Owner | `jmmana` |
   | Repository name | `AskYourData` |
   | Workflow name | `publish-sdks.yml` |
   | Environment name | `pypi` |

2. The first workflow run creates the project and turns the pending publisher into a normal trusted publisher of the project. From then on it is managed under the project, Settings, Publishing; there is nothing else to configure.
3. The upload from `pypa/gh-action-pypi-publish` generates attestations by default, so every file gets a signed provenance (see [the check](#pypi)).

### 3. npm: organization, first publish by hand, then trusted publisher

npm cannot configure a trusted publisher for a package that does not exist yet, and the `@askyourdata` scope must exist first.

1. Create the organization `askyourdata` on npmjs.com (Add organization). It owns the scope.
2. Publish once by hand. The account needs 2FA, and the publish asks for approval with the **security key** once:

   ```bash
   cd sdks/typescript
   pnpm install --frozen-lockfile && pnpm run build
   npm login
   npm publish --access public --tag beta
   ```

3. On npmjs.com, package `@askyourdata/client`, Settings, "Trusted Publisher", GitHub Actions:

   | Field | Value |
   |---|---|
   | Organization or user | `jmmana` |
   | Repository | `AskYourData` |
   | Workflow filename | `publish-sdks.yml` |
   | Environment name | `npm` |

   Under the allowed operations, tick **`npm publish`** (the workflow does not use any other operation).
4. npm shows the trusted publisher as **pending validation** until the first publish done by the workflow succeeds. That is normal: do not remove it. The version published by hand already exists, so the first workflow-driven release must use the next version.
5. Optional, recommended once the workflow has published: on the package settings choose "Require two-factor authentication and disallow tokens".

### 4. NuGet: trusted publishing policy

nuget.org, your username menu, "Trusted Publishing", "Create":

| Field | Value |
|---|---|
| Policy name | `AskYourData-GitHub` |
| Package owner | `jmmana` |
| Package glob | `AskYourData*` |
| Repository owner | `jmmana` |
| Repository | `AskYourData` |
| Workflow file | `publish-sdks.yml` |
| Environment | `nuget` |

The glob `AskYourData*` covers the package and its symbols (`.snupkg`). A policy for a package id that does not exist yet is active for 7 days until the first publish claims it; afterwards it is permanent. If the id is not free, reserve it first (Account, "Reserve ID prefix"). The workflow exchanges its OIDC token for an API key that lives one hour, through `NuGet/login` and the `NUGET_USER` variable.

## Cutting a release

1. **Bump the three versions in one pull request** (see the [version rule](#version-rule)). Example for the next beta: `0.1.0b2` in `pyproject.toml`, `0.1.0-beta.2` in `package.json` and in `Directory.Build.props`. Merge it to `main`.
2. **Tag the merge commit with the PyPI version** and push the tag:

   ```bash
   git switch main && git pull
   git tag sdk-v0.1.0b2
   git push origin sdk-v0.1.0b2
   ```

   Alternative without a tag: Actions, "Publish SDKs", Run workflow on `main`, input `0.1.0b2`. It refuses if the tag already exists or if the input differs from `pyproject.toml`.
3. **The `build` job** checks the ref and the three versions, runs every SDK's tests, builds, runs `twine check --strict`, `npm pack` and `dotnet pack`, and uploads the artifacts. Then `publish-pypi`, `publish-npm` and `publish-nuget` run in parallel; each waits for its environment approval if you set reviewers.
4. **Verify each registry** with the [commands below](#verifying-each-registry).

Re-running after a partial failure is safe: NuGet uses `--skip-duplicate`; PyPI and npm reject an existing version, so re-run only the failed job (Actions, the run, "Re-run failed jobs"). If a registry already has the version and another does not, do not bump: re-run the failed job.

## Verifying each registry

Run these after the workflow finishes. Replace the version. A registry can take a few minutes to show a new version.

### PyPI

```bash
curl -s https://pypi.org/pypi/askyourdata/json | python3 -c 'import sys,json; print(list(json.load(sys.stdin)["releases"]))'
python3 -m venv /tmp/ayd && /tmp/ayd/bin/pip install --pre "askyourdata==0.1.0b1" "httpx<1" && /tmp/ayd/bin/python -c "import askyourdata; print('ok')"
```

Attestations (the proof that this exact workflow built the file):

```bash
curl -s https://pypi.org/integrity/askyourdata/0.1.0b1/askyourdata-0.1.0b1-py3-none-any.whl/provenance \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["attestation_bundles"][0]["publisher"])'
```

Expected: `{'environment': 'pypi', 'kind': 'GitHub', 'repository': 'jmmana/AskYourData', 'workflow': 'publish-sdks.yml'}`. An HTTP 404 means the file has no attestation.

### npm

```bash
npm view @askyourdata/client dist-tags versions --json
npm view @askyourdata/client@0.1.0-beta.1 dist.attestations --json   # provenance, only for workflow publishes
mkdir /tmp/ayd-npm && cd /tmp/ayd-npm && npm init -y >/dev/null && npm install @askyourdata/client@beta && npm audit signatures
```

Expected: the version under the right dist-tag (`beta` for a prerelease, `latest` for a final one) and `1 package has a verified registry signature`. A version published by hand, as in the setup, has no `dist.attestations`; one published by the workflow with `--provenance` does. The package page then shows "Built and signed on GitHub Actions" and the trusted publisher stops saying "pending validation".

### NuGet

```bash
curl -s https://api.nuget.org/v3-flatcontainer/askyourdata/index.json
mkdir /tmp/ayd-nuget && cd /tmp/ayd-nuget && dotnet new console -o . >/dev/null && dotnet add package AskYourData --prerelease
```

Expected: the version in the list (the flat container updates within minutes; the search page can lag for hours) and `PackageReference for package 'AskYourData' version '0.1.0-beta.1' added`. The `.snupkg` appears on the package page under "Symbols".

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `build` fails: `sdks/typescript/package.json has X, expected Y` (or the same for `Directory.Build.props`) | The three versions do not agree | Bump all three with the [conversion rule](#version-rule), merge, and tag again |
| `build` fails on the first step with a ref error | The tag is not `sdk-v` plus the exact `pyproject.toml` version, or a manual run was not on `main` | Delete the wrong tag (`git push origin :refs/tags/sdk-vX`) and tag the right commit |
| `build` fails: a `.csproj` sets its own `<Version>` | The version in a project overrides `Directory.Build.props` | Remove it from the `.csproj` |
| `npm pack` fails with `ENOENT` when writing the tarball | The destination folder `npm-pack/` does not exist | `mkdir -p ../../npm-pack` before `npm pack --pack-destination ../../npm-pack` (the workflow does it) |
| `npm publish npm-pack/askyourdata-client-X.tgz` fails with `An unknown git error occurred` and `git ls-remote ssh://git@github.com/npm-pack/...` | npm reads a bare relative path `a/b.tgz` as the GitHub shorthand `user/repo` | Give a path npm cannot mistake: `./npm-pack/askyourdata-client-X.tgz`. This is the failure of the `npm` job on 2026-12-10 |
| `publish-npm`: `E404` or "Unable to authenticate" with a tokenless publish | The trusted publisher does not match: repository, workflow filename `publish-sdks.yml` or environment `npm`, or the `npm publish` operation is not ticked | Re-check the four fields of [step 3](#3-npm-organization-first-publish-by-hand-then-trusted-publisher) character by character |
| `publish-npm`: `You cannot publish over the previously published versions` | That version already exists (a re-run, or the manual first publish) | Bump to the next version; npm never allows overwriting |
| `publish-npm` needs npm 11.5.1 or newer | Trusted Publishing is not available in older npm | The job installs Node 24, which ships npm 11 |
| npm shows the trusted publisher as "pending validation" | No workflow publish has succeeded yet | Cut a release; it turns valid after the first successful workflow publish |
| `publish-pypi`: `invalid-publisher` | The pending or project publisher does not match owner, repository, workflow file or environment `pypi` | Compare with the table in [step 2](#2-pypi-pending-publisher-then-project-publisher) |
| `publish-pypi`: `File already exists` | That version was uploaded before; PyPI never reuses a version | Bump the version |
| `publish-nuget`: `NuGet/login` fails | `NUGET_USER` is not set, is the email instead of the profile name, or the policy does not match the repository, workflow file or environment `nuget` | Fix the variable or the policy ([step 4](#4-nuget-trusted-publishing-policy)). A policy for an id that was never published expires after 7 days |
| `publish-nuget`: 403 for the symbols package | The policy glob does not cover `.snupkg` | Use the glob `AskYourData*` |
| `pip install --pre askyourdata` installs `httpx 1.0` and `chat()` raises `TypeError: Client.__init__() got an unexpected keyword argument 'timeout'` | `--pre` also allows prerelease dependencies, and the SDK declares `httpx>=0.27` | `pip install --pre askyourdata "httpx<1"`; the durable fix is to cap the dependency in `sdks/python/pyproject.toml` in the next release |
| `dotnet add package` fails with `NU1301: The local source '...' doesn't exist` | A machine-wide NuGet config points at a missing local folder | Add a `nuget.config` next to the project with only `https://api.nuget.org/v3/index.json`, or pass `--source` |
