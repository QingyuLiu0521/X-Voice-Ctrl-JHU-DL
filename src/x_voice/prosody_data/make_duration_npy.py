# coding=utf-8
"""
Write <stem>.duration.npy next to every existing Step5 chunk arrow (one-off for arrows built before 1111; new runs of
prepare_prosody_data.py write it themselves). Read by model/dataset_prosody.load_dataset_prosody for DynamicBatchSampler,
replacing data["duration"] (a lazy datasets Column with datasets>=4 -> per-row formatting for ~72M rows).

Format: float64 np.ndarray, one value per arrow row in arrow order (= the arrow's duration column, exact copy).
Resumable: an arrow whose sidecar is newer than the arrow and has the same row count is skipped.
Usage: python make_duration_npy.py [--arrow-root R] [--langs zh,en,de,es,fr]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))  # src/ -> import x_voice without installing
from datasets import Dataset  # noqa: E402

from x_voice.model.dataset_prosody import _part_durations, write_duration_sidecar  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrow-root", default=f"{os.environ.get('XVOICE_DATA_ROOT', 'data')}/LEMAS/xvoice_prosody")
    ap.add_argument("--langs", default="zh,en,de,es,fr")
    a = ap.parse_args()
    t0 = time.time(); n_new = n_skip = rows = 0
    for l in a.langs.split(","):
        for f in sorted(glob.glob(os.path.join(a.arrow_root, l, "*.arrow"))):
            part = Dataset.from_file(f)
            d, valid = _part_durations(f, part)   # valid sidecar -> skip; otherwise d is read from the arrow column
            rows += len(d)
            if valid:
                n_skip += 1; continue
            write_duration_sidecar(f, d)
            n_new += 1
            if n_new % 20 == 0:
                print(f"  {n_new} written ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: written {n_new}, skipped {n_skip}, rows {rows}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
