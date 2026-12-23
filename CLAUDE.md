# PeTu

Python package `petu` (Poetry): a fully automated pipeline for segmenting pediatric brain tumors with a 3D nnU-Net model trained on co-registered T1c, T1n, T2w and T2f MRI. Output regions: T2-hyperintense region, enhancing tumor and cystic component.

## Layout
- `petu/`: package with the subpackage `utils`. `tests/`: pytest suite. `docs/source/`: Sphinx documentation. `CONTRIBUTING.md`.

## Commands
```bash
poetry install --with dev
poetry run pytest
poetry run flake8 . --select=E9,F63,F7,F82
```
Python ^3.10. Versions come from git tags (poetry-dynamic-versioning).

## Project-specific review points
- The model is trained on pediatric data from one hospital. Statements in documentation about generalization or performance must match the paper or the README, review wording that claims more.
- Channel order and label values of the nnU-Net input and output must stay consistent.

## Rules for reviews and answers

- This repository is public, so everything you write here is public. Never quote patient data, credentials or private information about people.
- Claude pushes only when a user with write access asks for it with `@claude`. It never pushes to the default branch and never force-pushes. It works on the branch of the pull request, or on a new branch. For a pull request from a fork it pushes to a branch `pr-N` of this repository, not to the fork. A review that nobody asked to fix does not push.
- Report problems that a change introduces and that you checked, with the file and line. Do not comment on formatting: the lint workflow checks it with black, and a separate autoformat workflow fixes it. Never write a slash command (a word that starts with `/`) in a comment, because comments can trigger that workflow.
- Check the numerics of image code: array axes and orientation, voxel spacing, dtype and value range, and whether label maps stay integer-valued.
- Check that a change keeps the public API and the documented behavior (README and the Sphinx documentation in `docs/source`, where the repository has one) consistent, and that new behavior has a test.
