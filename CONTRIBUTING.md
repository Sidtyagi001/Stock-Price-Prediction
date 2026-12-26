# Contributing to Stock AI Prediction & Intelligence Platform

Thank you for your interest in improving **QuantSight AI**!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/Sidtyagi001/Stock-Price-Prediction.git
   cd Stock-Price-Prediction
   ```
2. Create a Python 3.11+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the test suite before submitting changes:
   ```bash
   pytest -v
   ```

## Engineering Guidelines

- **No future-data leakage:** Every new indicator, scaler, or split must be strictly causal and chronologically ordered.
- **No fabricated data:** Market data failures must surface explicit errors rather than synthetic fallback prices.
- **Append-only tracking:** Never modify past forecasts when updating model code or training new versions.
- **Keep original artifacts:** Do not delete or overwrite `AAPL.csv` or `Stock_Price_Prediction(Data_Science).ipynb`.
- **Add tests:** Any new feature, model, or data provider should include unit tests in `tests/`.

## Submitting a Pull Request

1. Create a feature branch (`git checkout -b feat/your-feature`).
2. Commit clear, focused changes.
3. Ensure `pytest -v` passes.
4. Open a pull request describing the motivation, changes, and verification steps.
