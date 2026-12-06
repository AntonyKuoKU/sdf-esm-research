"""Locations inside post_submission/: experiments that read another experiment's results use EXP/<folder>/<file>."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"

def find(name, here=None):
    """here/name if it exists, else the first experiments/**/name (results moved to their own experiment folder)."""
    if here is not None and (Path(here) / name).exists(): return Path(here) / name
    hits = sorted(EXP.rglob(str(name))); return hits[0] if hits else (Path(here or EXP) / name)
