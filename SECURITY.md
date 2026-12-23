# Security Policy

## Supported versions

Only the latest release on the `main` branch receives security updates.

## Reporting a vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Send details to the maintainer (Benito August, B-GUST, https://bgustops.com)
through the repository's private vulnerability reporting channel, or by email
using the contact listed on the project page. Include:

- A clear description of the vulnerability and its impact.
- Steps to reproduce (minimal reproducer preferred).
- Affected versions and commit hashes.
- Any suggested mitigation or fix.

We will acknowledge receipt within 5 business days and keep you informed of the
remediation timeline. Public disclosure is coordinated after a fix is available.

## Scope

In scope: the `bgustssm` Rust crate, CLI (`src/main.rs`), CUDA/C11 kernels
(`kernels/`), and the `.bssm` container format (`src/format.rs`).

Out of scope: third-party dependencies, downstream consumers
(`bgustinfer`, `bgusttrainer`), and model weights distributed separately.

## Third-party dependencies

`bgustssm` depends on `memmap2`, `cc`, `crc32fast`, `tokenizers`, `anyhow`,
`clap`, `serde`, `thiserror`, `tracing`, and `tempfile` (dev). Vulnerabilities
in these crates should be reported to their respective maintainers; we track the
dependency tree via `Cargo.lock` and upgrade on a regular cadence.
