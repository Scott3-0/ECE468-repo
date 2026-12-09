"""Put the project root on sys.path and select the Keras torch backend."""

import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
