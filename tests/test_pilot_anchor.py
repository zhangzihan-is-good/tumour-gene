import json
import math
import subprocess
import unittest
from pathlib import Path

from tumour_gene import additional_patients


class PilotAnchorTest(unittest.TestCase):
    def test_equality_and_adjacent_ratios(self):
        cases = []
        expected = []
        for source, existing, requirement, pilot, ratio in (
            ("panel", 128, 40, 12, 0.234375),
            ("panel+xverse", 64, 32, 6, 0.111328125),
        ):
            for value in (math.nextafter(ratio, 0), ratio, math.nextafter(ratio, 1)):
                cases.append(dict(panel_size=300, quantity="c", case="one_missing", source=source,
                                  existing_patients=existing, n_req=requirement, pilot_n=pilot, pilot_v=value))
                expected.append(pilot + int(value > ratio))

        python_counts = [additional_patients(**case)["paper_rule_n"] for case in cases]
        self.assertEqual(python_counts, expected)

        page = Path(__file__).resolve().parents[1] / "calculator/index.html"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
function section(id) {
    const pattern = new RegExp('<script\\b[^>]*\\bid="' + id + '"[^>]*>([\\s\\S]*?)</script>');
    return html.match(pattern)[1];
}
const data = JSON.parse(section("data"));
const calculate = vm.runInNewContext(section("engine") + "\nadditional_patients");
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(cases.map(input => calculate(input, data).paper_rule_n)));
"""
        output = subprocess.run(["node", "-e", script, str(page)], input=json.dumps(cases),
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(output.stdout), expected)


if __name__ == "__main__":
    unittest.main()
