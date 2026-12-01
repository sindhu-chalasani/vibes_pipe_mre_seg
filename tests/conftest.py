import sys
from pathlib import Path

# the codebase imports both `src.vibes_pipe...` and `vibes_pipe...`
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
