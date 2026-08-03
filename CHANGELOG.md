# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- Installable `fraud_detection` package and command-line interface.
- Reproducible training pipeline with chronological evaluation.
- Input validation, deterministic feature engineering, tests, linting, and CI.
- Dependency constraints compatible with the versioned model artifact.

### Changed

- Flattened the repository structure and renamed the notebook.
- Aligned the stored metadata with the final recorded notebook metrics.
- Replaced the working-directory-dependent inference script with project-relative paths.

### Removed

- Empty dataset placeholder and invalid inference example.
- Duplicate blank precision-recall images.
