"""Offline reproduction of the published scores. Python 3.10+, stdlib only."""
import sys

if not __debug__:
    sys.exit("Verification needs assertions. Run without -O or PYTHONOPTIMIZE.")

import reference
import matched
from one_step import experiment as one_step
from continual import experiment as continual
from continual import priority, contrast


if __name__ == "__main__":
    print("\n[1] Exact bounds for four probes")
    reference.report()
    matched.verify()
    print("\n[2] One-step controls, 240 responses")
    one_step.verify()
    print("\n[3] Continual learning, 4,896 predictions")
    continual.verify()
    print("\n[4] Uniform vs. loss-increase replay")
    priority.verify()
    print("\n[5] Paired vs. shuffled replay")
    contrast.verify()
    print("\nAll reference checks passed.")
