# REUSE licensing metadata

The repository is adopting the [REUSE Specification](https://reuse.software/)
to make file-level licensing and copyright information machine-readable.
The project license remains [Apache-2.0](../LICENSE); existing notices and
third-party licensing terms must be preserved.

To inspect the current status locally, install the same tool version used by CI
and run the audit from the repository root:

```bash
python -m pip install reuse==6.3.0
reuse lint
```

The initial audit is informational: many files still lack REUSE-readable
copyright information, and the origins and terms of some assets and datasets
need review. The CI job reports a warning when the audit does not pass; a green
job does not mean the repository is REUSE-compliant. Do not assign copyright
holders or license terms to files without evidence, and retain existing file
headers and notices when adding metadata.

For files that cannot carry headers, use a `.license` sidecar or an explicit
annotation in [REUSE.toml](../REUSE.toml), following the REUSE documentation.
Add the corresponding license text under `LICENSES/` for every SPDX license
used. Review file provenance and resolve the remaining audit findings before
making `reuse lint` a required CI check.
