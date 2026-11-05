"""Compatibility launcher; use ``python -m src.train_nist20`` for training."""
from src.train_nist20 import main


if __name__ == "__main__":
    raise SystemExit(main())
