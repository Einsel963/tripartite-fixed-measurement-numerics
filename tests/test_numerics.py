"""Focused deterministic and smoke tests for the imported numerical workflow."""

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fixed_measurement_numerics import numerics_core
from fixed_measurement_numerics import numerics_io
from fixed_measurement_numerics import numerics_optim


class NumericalWorkflowTests(unittest.TestCase):
    def test_internal_convention_and_construction_checks(self) -> None:
        report = numerics_core.run_internal_tests(seed=20260713)
        self.assertLessEqual(report["overall_max_abs"], report["tolerance"])

    def test_optimizer_known_limits_and_radial_solvers(self) -> None:
        numerics_optim._smoke_test()

    def test_immutable_io_and_promotion(self) -> None:
        numerics_io._self_test()


if __name__ == "__main__":
    unittest.main()
