import unittest
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate import canonical_runtime_config, compare_runtime_fields, json_safe


class GenerateRuntimeComparisonTests(unittest.TestCase):
    def test_runtime_exports_are_independent_and_typed(self):
        fields = [
            {
                "field": "count",
                "default_source": {"json": "0"},
                "runtime_provenance": {
                    "cpp": {"consumer": "cpp"},
                    "rust": {"consumer": "rust"},
                },
            },
            {
                "field": "name",
                "default_source": {"json": '"default"'},
                "runtime_provenance": {
                    "cpp": {"consumer": "cpp"},
                    "rust": {"consumer": "rust"},
                },
            },
        ]
        cpp, cpp_extra = canonical_runtime_config(
            {"count": 1, "name": "cpp", "preset": "3dgs"}, {"count", "name"}, "cpp"
        )
        rust, rust_extra = canonical_runtime_config(
            {"count": 2, "name": "rust", "schema_version": 1}, {"count", "name"}, "rust"
        )
        self.assertEqual(cpp_extra, ["preset"])
        self.assertEqual(rust_extra, ["schema_version"])
        self.assertNotEqual(cpp, rust)
        comparison, summary = compare_runtime_fields(
            fields, cpp, rust, {"count": 0, "name": "default"}, "a" * 40
        )
        self.assertEqual(summary["fields"], 2)
        self.assertEqual(summary["missing_fields"], 0)
        self.assertEqual(summary["numeric_differences"], 1)
        self.assertEqual(comparison[0]["cpp_value"], 1)
        self.assertEqual(comparison[0]["rust_value"], 2)
        self.assertEqual(comparison[0]["reference_head"], "a" * 40)

    def test_nonfinite_runtime_values_have_valid_fixture_encoding(self):
        self.assertEqual(json_safe(float("inf")), "Infinity")
        self.assertEqual(json_safe(float("-inf")), "-Infinity")
        self.assertEqual(json_safe(float("nan")), "NaN")

    def test_checked_fixture_has_no_unresolved_runtime_differences(self):
        fixture = Path(__file__).parents[2] / "fixtures/ae0102/effective-config-comparison.json"
        comparison = json.loads(fixture.read_text())
        summary = comparison["summary"]
        self.assertEqual(summary["fields"], 251)
        self.assertEqual(summary["missing_fields"], 0)
        self.assertEqual(summary["type_mismatches"], 0)
        self.assertEqual(summary["value_differences"], 0)
        self.assertEqual(summary["semantic_differences"], 0)


if __name__ == "__main__":
    unittest.main()
