import os


def require_file(path, hint: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' not found. Run {hint} first.")
