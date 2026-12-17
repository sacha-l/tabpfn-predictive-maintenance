"""Shared code for the workshop, the demo app and the benchmarks."""

import os
import sys

# On macOS, XGBoost and PyTorch (used by TabPFN) each ship their own OpenMP
# runtime. Loaded into one process, they can deadlock: the first TabPFN call
# then hangs with no error. One OpenMP thread avoids it. This must run before
# either library is imported, which is why it lives here. Set OMP_NUM_THREADS
# yourself to override it.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
