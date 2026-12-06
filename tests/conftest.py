# faiss and torch each bundle their own OpenMP runtime (libomp) on macOS. If faiss loads
# first, torch's multithreaded kernels can crash with a segmentation fault, e.g. when
# tests/test_latency.py runs on its own. Loading torch first avoids it.
import torch  # noqa: F401
