# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Go command-line ingestion with bounded streaming, checksum manifests, and immutable raw files.
- Python demand aggregation, observation validation, baseline forecasts, rolling-origin evaluation, and origin-safe feature generation.
- A loopback-only Go API and local browser workbench for forecast and evaluation artifacts.
- Contributor guidance, security reporting, project scope, methodology, and data attribution documentation.

### Security

- Restrict the local API to loopback addresses and validate artifact paths and contents before serving them.
