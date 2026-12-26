# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this repository, please **do not** open a public issue containing sensitive details or credentials. Report it privately via GitHub Security Advisories on the repository.

## Security Practices

- **API Credentials:** Store optional provider keys (`ALPHA_VANTAGE_API_KEY`, `FMP_API_KEY`) in a local `.env` file only. `.env` is excluded via `.gitignore`.
- **Never commit secrets:** Do not hardcode API keys, tokens, or personal credentials in source code, notebooks, or screenshots.
- **Local Artifacts:** Trained model artifacts (`artifacts/models/`), caches (`artifacts/cache/`), and the prediction database (`artifacts/predictions.db`) are local runtime files and excluded from Git.
- **No Financial Execution:** This application is an analytical research dashboard only; it does not execute brokerage trades or connect to trading accounts.
