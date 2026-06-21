"""
build_dataset.py  (compatibility shim)
=======================================
The dataset generator now lives in `make_dataset.py`. This shim keeps older
commands working: running `python code/build_dataset.py ...` simply forwards to
the same generator.

Use either:
    python code/make_dataset.py --train 6000 --val 300 --seed 1337
    python code/build_dataset.py --train 6000 --val 300 --seed 1337
"""

from make_dataset import main

if __name__ == "__main__":
    main()
