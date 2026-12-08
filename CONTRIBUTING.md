# Contributing to Bootleg

Bug reports and pull requests are welcome.

## Issues

Please open a GitHub issue with enough detail to reproduce the problem: the command and config you ran, the full error, and your PyTorch version.

## Pull requests

1. Fork the repository and create your branch from `main`.
2. Install the development tools and the pre-commit hooks:
   ```bash
   pip install -r requirements-dev.txt
   pre-commit install
   ```
3. Format your changes with `black` and `isort` (line length and other settings are configured in the repository).
4. Run the tests with `pytest tests/`.
5. Prefix the commit subject with one of `ENH:`, `BUG:`, `CFG:`, `MNT:`, `RF:`, `DOC:`, `TST:` (optionally preceded by `Eval:` for changes to the evaluation code).

## License

By contributing, you agree that your contributions will be licensed under the [LICENSE](./LICENSE) file in the root directory of this source tree.
