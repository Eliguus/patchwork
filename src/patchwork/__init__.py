"""Patchwork: a coding agent written from scratch, and a harness that measures agents."""

import os

# numpy's OpenBLAS reserves memory for every CPU core, about 700 MB on a 12-thread laptop. We do
# no heavy linear algebra, and the model needs that memory. This must run before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"
