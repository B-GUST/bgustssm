# Contributing to `bgustssm`

Thank you for considering a contribution to `bgustssm`! This project is a
minimalist Rust + C11/SIMD + CUDA inference engine for Mamba-2, Hybrid SSM, and
Reversible models with constant O(1) state memory, licensed under Apache-2.0.

## How to contribute

1. **Fork the repository** and create a feature branch from `main`.
2. **Reproduce the issue** (bug report) or describe the feature (proposal) in an
   issue before opening a pull request, so we can align on scope.
3. **Keep changes small and focused.** One pull request = one logical change.
4. **Add or update unit tests** for every new behavior. Run
   `cargo test --offline --lib` and `cargo clippy --offline --no-deps --all-targets -- -D warnings`
   and make sure both pass in green before requesting review.
5. **Follow the existing code style** (Rustfmt default, Clippy lints). C kernels
   follow the C11 style used in `kernels/ssm_kernels.c` (`-Wall -Wextra -Werror`).
6. **Update documentation** (`README.md`, `THIRD_PARTY_LICENSES.md`, `llms.txt`)
   when your change affects architecture, CLI, modules, or third-party credits.
7. **Do not introduce secrets, undeclared network calls, or unjustified
   dependencies.** All new crates must be justified in the pull request.
8. **Sign off your commits** (`git commit -s`) to certify you have the right to
   submit the contribution under the Apache-2.0 license.

## Reporting security issues

Please see [SECURITY.md](./SECURITY.md) before opening a public issue for a
security concern.

## License

By contributing, you agree that your contributions will be licensed under the
Apache License, Version 2.0 (see `LICENSE`).
