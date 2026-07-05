from pathlib import Path
import sys

import torch


PUBLIC_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PUBLIC_ROOT / "code"

for path in [CODE_DIR, PUBLIC_ROOT]:
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


def pytest_configure(config):
    torch.set_num_threads(1)
