"""Phase identification cases on the six SimBench LV feeders (use case 3).

Truth: every customer (bus with load and/or PV) on a random phase; documented
phases (1 - DOCERR) correct. Measurements: customer smart meter |V| of its phase
(Class 0.5) and P, Q (1%); substation LV busbar |V| per phase (Class 0.5).
Used by exp_final_phase.py, exp_liu_cluster.py and ../../uc3_siamese_method/siamese.py.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from paths import TOPO, SB_CODE, SB_WORK, FW_CODE, FW_WORK, FW_DATA  # noqa: E402
import sys
import zlib

import numpy as np

sys.path.insert(0, SB_CODE)
sys.path.insert(0, TOPO)
from phase_sim import Feeder, PH  # noqa: E402
from topology.data import SIMBENCH_FEEDERS  # noqa: E402

DOCERR = float(__import__('os').environ.get('DOCERR', '0.20'))   # share of wrong documentation (0.20 = 80% correct)
SEEDS = range(12)
import meas_cfg as MC  # noqa: E402  (SIGV, SIGPQ; defaults = main experiments)
SV = MC.SIGV
UNKNOWN = float(__import__('os').environ.get('UNKNOWN', '0'))   # share of customers with no recorded phase (final_method)


def make_case(f, d, cust, seed):
    rng = np.random.default_rng(zlib.crc32(f"{seed}".encode()) + len(cust))
    pos = {b: k for k, b in enumerate(d["buses"])}
    truth = rng.integers(0, 3, len(cust))
    S = np.zeros((len(d["V"]), len(f.order), 3), complex)
    Sc = np.zeros((len(d["V"]), len(cust)), complex)
    for i, b in enumerate(cust):
        s = 3 * (d["P"][:, pos[b]] + 1j * d["Q"][:, pos[b]])     # whole bus on one phase
        S[:, f.idx[b], truth[i]] = s; Sc[:, i] = s
    V = np.abs(f.solve(S))
    Vc = V[:, [f.idx[b] for b in cust], truth] + rng.normal(0, SV, (len(V), len(cust)))
    Vs = V[:, 0, :] + rng.normal(0, SV, (len(V), 3))
    Sm = Sc.real * (1 + rng.normal(0, MC.SIGPQ, Sc.shape)) + 1j * Sc.imag * (1 + rng.normal(0, MC.SIGPQ, Sc.shape))
    doc = truth.copy()
    flip = rng.choice(len(cust), size=max(1, round(DOCERR * len(cust))), replace=False)
    for i in flip:
        doc[i] = (truth[i] + rng.integers(1, 3)) % 3
    if UNKNOWN > 0:                                       # no phase recorded (independent of the errors)
        ru = np.random.default_rng(zlib.crc32(f"unk{seed}".encode()) + len(cust))
        doc[ru.choice(len(cust), size=int(round(UNKNOWN * len(cust))), replace=False)] = -1
    return dict(truth=truth, doc=doc, Vc=Vc, Vs=Vs, S=Sm, S_true=Sc)
