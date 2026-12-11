# Release process

Release candidates and final releases are made from commits merged into `main`.
Agree on the release scope with maintainers and choose a human release manager
before starting. Agents may prepare release materials for review, but must not
create or publish GitHub releases, push release tags, or approve deployments.
In the examples below, replace `1.21.0` with the intended version.

## Prepare the release

1. Review changes since the previous release, open issues and pull requests.
   Agree which fixes are required and which can wait.
2. Update [CHANGELOGS.md](CHANGELOGS.md), including new features, bug fixes,
   compatibility changes, deprecations, and known issues. Check the Python and
   dependency requirements and the versions covered by CI.
3. Confirm that the release manager can create GitHub releases and that the
   `release` environment and PyPI trusted publisher are configured for
   `.github/workflows/release.yml`. Confirm that human reviewers are configured
   and check the current self-review, administrator bypass, wait timer and tag
   restriction settings before publishing.
4. Validate the intended release commit: review the complete CI results,
   including external status checks, and investigate failures. Build the wheel
   and source distribution, run `twine check`, and test installation and
   representative model conversions in clean environments.

## Release candidates

1. Open a PR against `main` setting `__version__` in
   [skl2onnx/__init__.py](skl2onnx/__init__.py) to `1.21.0rc1`. Include any
   remaining release notes or preparation changes. Review and merge it after
   checks pass.
2. Verify that the exact merged commit on `main` has passed the relevant checks
   and that its package version matches the intended tag. Check that the tag
   does not already exist. The human release manager creates and publishes the
   GitHub release targeting that commit, with tag `1.21.0rc1`, marked as a
   **pre-release**. Include testing instructions and known issues in the notes.
3. Publishing the GitHub release triggers
   [release.yml](.github/workflows/release.yml), which builds the distributions,
   checks their metadata and publishes them to PyPI using trusted publishing.
   The job waits for approval of the `release` environment and its configured
   wait timer before it runs, unless an administrator bypasses the rules when
   bypass is enabled. The release process requires a human reviewer to approve
   the deployment even when bypass is available; agents must not approve it.
   The environment gate protects the PyPI workflow; it does not
   prevent a person or credential with repository write access from creating a
   GitHub release. Check the workflow result and verify both artifacts and
   their metadata on PyPI. Pre-releases are uploaded to production PyPI, not
   TestPyPI.
4. Ask users and maintainers to test the candidate. Install it explicitly with
   `python -m pip install --pre skl2onnx==1.21.0rc1`, and compare representative
   ONNX Runtime predictions with scikit-learn.
5. Merge selected fixes into `main`. If another candidate is needed, open and
   merge a version PR for `1.21.0rc2`, then repeat the checks and publish steps
   using the exact merged `main` commit and matching tag. Repeat for later
   candidates as needed.

## Final release

1. After candidate validation and release-scope review, update the changelog
   and release notes. Open a PR that sets `__version__` to `1.21.0`, without
   an `rc` suffix. Review and merge it into `main` after checks pass.
2. Check the exact merged commit, its complete CI results and the package
   version, and confirm the tag does not already exist. The human release
   manager creates and publishes a GitHub final release targeting that commit
   with the matching tag `1.21.0`. A human reviewer approves the protected
   publishing job.
3. Verify that the release workflow succeeded and that PyPI has the expected
   version, wheel and source distribution. Install the published package in a
   clean environment and run a representative conversion and inference check.
4. Announce the release, and decide and prepare the next development version
   on `main`.

Published tags must not be moved or reused, and an uploaded PyPI distribution
cannot be replaced under the same version. If a candidate or release needs a
correction, publish a new version. Creating a draft GitHub release does not
publish a package; publishing a release does.
