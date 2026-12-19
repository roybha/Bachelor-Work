import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

def dets(rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)

def run_all(namespace):
    failed = 0
    for name in sorted(namespace):
        func = namespace[name]
        if name.startswith("test_") and callable(func):
            try:
                func()
                print("OK  ", name)
            except AssertionError as error:
                print("FAIL", name, error)
                failed += 1
    sys.exit(1 if failed else 0)