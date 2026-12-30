import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare_sft.py")

class PairedComparisonTest(unittest.TestCase):
    def test_matched_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            cases = [dict(user=0, n_obs=0, set=1), dict(user=0, n_obs=1, set=1)]
            for name, field, vals in [("gold", "label", [0, 2]),
                                      ("before", "rec", [1, 2]),
                                      ("after", "rec", [0, 1])]:
                with (p / f"{name}.jsonl").open("w") as f:
                    for case, val in zip(cases, vals):
                        f.write(json.dumps({**case, field:val})+"\n")
            run = subprocess.run([sys.executable,str(SCRIPT), "--gold", str(p/"gold.jsonl"),
                                  "--before",str(p/"before.jsonl"),"--after",str(p/"after.jsonl"),
                                  "--out",str(p/"out")], capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            import csv
            with (p/"out"/"summary.csv").open() as f:
                row=next(csv.DictReader(f))
            self.assertEqual(row["delta_percentage_points"],"0.0")
            self.assertEqual(row["improved"],"1")
            self.assertEqual(row["regressed"],"1")


class InvalidInputTest(unittest.TestCase):
    def test_incomplete_coverage_rejected(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('compare_sft', SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'cases.jsonl'
            p.write_text(json.dumps({'user': 0, 'n_obs': 0, 'set': 0, 'label': 0})+'\n', encoding='utf8')
            loaded = mod.load_jsonl(p, 'label')
            self.assertEqual(len(loaded), 1)
            with p.open('a', encoding='utf8') as f:
                f.write(json.dumps({'user': 0, 'n_obs': 0, 'set': 0, 'label': 1})+'\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                mod.load_jsonl(p, 'label')

    def test_missing_case_causes_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            def write(name, rows):
                (p/f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf8')
            x={'user':0,'n_obs':0,'set':0}; y={'user':0,'n_obs':1,'set':0}
            write('gold',[{**x,'label':0},{**y,'label':2}])
            write('before',[{**x,'rec':0},{**y,'rec':2}])
            write('after',[{**x,'rec':0}])
            run=subprocess.run([sys.executable,str(SCRIPT),'--gold',str(p/'gold.jsonl'),'--before',str(p/'before.jsonl'),'--after',str(p/'after.jsonl'),'--out',str(p/'out')],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('Incomplete paired coverage',run.stderr)

if __name__ == "__main__":
    unittest.main()

# Additional tests in this file can exercise the original flight-label adapter
# once representative public labels are available locally.
