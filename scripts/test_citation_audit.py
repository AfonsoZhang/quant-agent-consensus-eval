"""Check retained role outputs and packet-matched counterexamples without an API key."""

import copy
import json
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_citations import (
    ROOT, SCHEMAS, audit, available_ids, candidate_schema, frozen_rows, validate_candidate,
)


class CitationTests(unittest.TestCase):
    def test_historical_diagnostics_and_retained_outputs(self):
        before = copy.deepcopy(SCHEMAS)
        report = audit()
        self.assertEqual(report["counts"], {
            "eligible": 120, "late": 30, "ok": 76, "retained_role_outputs": 529,
            "known_id_mismatch": 27, "unknown_id": 7, "risk_without_reference": 10,
        })
        self.assertEqual(report, json.loads((ROOT / "docs/citation_audit.json").read_text(encoding="utf-8")))
        self.assertEqual(before, SCHEMAS)

    def test_one_control_for_each_saved_failure(self):
        # Failed response bodies were not saved. Use clearly synthetic minimal mutations.
        failed = {(f["asof"], f["symbol"]): f for f in audit()["failures"]}
        tested = 0
        for trace in frozen_rows():
            k = trace["asof"], trace["quant"]["symbol"]
            if k not in failed:
                continue
            with self.subTest(key=k):
                packet = trace["evidence_packet"]
                first, second = sorted(available_ids(packet))[:2]
                failure = failed[k]
                role = failure["role"]
                props = SCHEMAS[role]["properties"]
                if role == "risk_judge":
                    output = dict(scorecard={name: 3 for name in props["scorecard"]["properties"]},
                                  direction="NEUTRAL", confidence=.5, bull_bear_divergence=.5,
                                  key_risks=[f"test [{first}]"], key_catalysts=[],
                                  judge_summary=f"test [{first}]", cited_evidence_ids=[first])
                else:
                    field = next(name for name in props if name != "cited_evidence_ids")
                    output = {field: f"test [{first}]", "cited_evidence_ids": [first]}
                validate_candidate(role, output, packet)
                if failure["reason"] == "risk_without_reference":
                    output["key_risks"].append("uncited")
                elif failure["reason"] == "unknown_id":
                    output["cited_evidence_ids"].append("TEST-NOT-IN-PACKET")
                else:
                    output["cited_evidence_ids"] = [second]
                with self.assertRaises((ValidationError, ValueError)):
                    validate_candidate(role, output, packet)
                tested += 1
        self.assertEqual(tested, 44)

    def test_absent_information_and_empty_packet(self):
        packet = {"evidence": {}}
        role = "fundamental_analyst"
        Draft202012Validator.check_schema(candidate_schema(role, packet))
        validate_candidate(role, {"fundamental_view": "信息缺失", "cited_evidence_ids": []}, packet)
        with self.assertRaises(ValidationError):
            validate_candidate(role, {"fundamental_view": "[TEST-1]", "cited_evidence_ids": ["TEST-1"]},
                               packet)


if __name__ == "__main__":
    unittest.main()
