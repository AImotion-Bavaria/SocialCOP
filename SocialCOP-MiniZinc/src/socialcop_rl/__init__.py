"""Compatibility for legacy MiniZinc experiments run from the source checkout."""
from pathlib import Path

__path__.insert(0, str(Path(__file__).resolve().parents[3] / "SocialCOP-RL/src/socialcop_rl"))
