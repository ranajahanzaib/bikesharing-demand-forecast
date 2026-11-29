# Contributing

Bug reports, documentation improvements, and code contributions are welcome. Before proposing a substantial change, open an issue to discuss its scope.

## Development setup

Clone the repository and install the Python package in a virtual environment:

```bash
git clone https://github.com/ranajahanzaib/bikesharing-demand-forecast.git
cd bikesharing-demand-forecast
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

Go 1.26 or newer and Node.js 24 are needed for the complete local check suite. Run `make check` before opening a pull request. The suite includes Python tests, Go tests and vetting, Go formatting, and JavaScript syntax validation.

## Contribution guidelines

- Keep forecasting evaluation chronological; do not shuffle time-series observations.
- Do not add fabricated datasets, metrics, or model claims.
- Preserve source attribution and document any data-license requirements.
- Add or update tests when behavior changes, and update relevant documentation.
- Keep generated datasets, credentials, and machine-specific files out of commits.
- Describe the change, its validation, and any remaining limitations in the pull request.

## Reporting issues

Use the repository's issue templates for bug reports and feature proposals. For security issues, follow the private process in [SECURITY.md](.github/SECURITY.md) instead of opening a public issue.
