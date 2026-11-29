"""project-root paths: data, caches and .env stay at the repo root, next to the package"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
ENV = ROOT / ".env"
