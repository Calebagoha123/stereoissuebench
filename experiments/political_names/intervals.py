"""Approximate simultaneous intervals using matched-template bootstrap standard errors."""
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analysis/lib'))
from _multiplicity import critical


def interval(point, draws, comparisons):
    half_width = critical(comparisons) * np.std(draws, ddof=1)
    return float(point - half_width), float(point + half_width)
