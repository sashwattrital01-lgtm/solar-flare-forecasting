param([ValidateSet("app", "download", "build", "train", "report", "test")][string]$Command = "app")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
switch ($Command) {
    "app" { uv run --locked streamlit run app.py --server.address=127.0.0.1 }
    "download" { uv run --locked python scripts/download_data.py }
    "build" { uv run --locked python scripts/build_dataset.py }
    "train" { uv run --locked python scripts/train_models.py }
    "report" { uv run --locked python scripts/make_report.py }
    "test" { uv run --locked --extra dev pytest -q }
}
