"""Measurement settings shared by the case generators (final_method experiments). Defaults = the main experiments,
so a script that is run without these variables gives exactly the earlier cases.

  SIGV     standard deviation of the voltage-magnitude noise, p.u. (0.0025 = accuracy class 0.5; 0.001 class 0.2;
           0.005 class 1.0)
  SIGPQ    relative standard deviation of the P and Q noise (0.01 = 1%)
  DWIN     moving-average window of the variance distance in distribution, samples of 15 min (15 = about 4 h)
  DWIN_FW  the same in transmission, hourly samples (4 = 4 h)
"""
import os

SIGV_SET = "SIGV" in os.environ                    # True only when a scenario changes the voltage noise
SIGV = float(os.environ.get("SIGV", "0.0025"))
SIGPQ = float(os.environ.get("SIGPQ", "0.01"))
DWIN = int(os.environ.get("DWIN", "15"))
DWIN_FW = int(os.environ.get("DWIN_FW", "4"))
