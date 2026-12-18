"""Run gromo's unittest suite (discover -s tests -t .) and record each test's outcome as JSON.

Usage (cwd = snapshot root, PYTHONPATH=<snapshot>/src): python run_suite_json.py <out.json>
"""
import json
import sys
import unittest

import gromo


class RecordingResult(unittest.TextTestResult):
    """TextTestResult that also stores {test id: outcome}."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes: dict[str, str] = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes[test.id()] = "ok"

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test.id()] = "FAIL"

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes[test.id()] = "ERROR"

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes[test.id()] = "skipped"

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcomes[test.id()] = "expected failure"

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.outcomes[test.id()] = "unexpected success"

    def addSubTest(self, test, subtest, outcome):
        super().addSubTest(test, subtest, outcome)
        if outcome is not None:
            self.outcomes[subtest.id()] = "FAIL(subtest)"


print("gromo.__file__ =", gromo.__file__, flush=True)
suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
runner = unittest.TextTestRunner(resultclass=RecordingResult, verbosity=1)
result = runner.run(suite)
json.dump(result.outcomes, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print(f"recorded {len(result.outcomes)} outcomes")
