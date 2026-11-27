import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from run_prompt import load_prompt


class LoadPromptTests(unittest.TestCase):
    def test_reads_prompt_from_json(self):
        prompt = load_prompt(Path(__file__).resolve().parents[1] / "prompt.json")

        self.assertIn("16:9", prompt)
        self.assertIn("vector", prompt)

    def test_rejects_missing_prompt_field(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prompt.json"
            path.write_text('{"description": "no prompt"}', encoding="utf-8")

            with self.assertRaises(SystemExit):
                load_prompt(path)


if __name__ == "__main__":
    unittest.main()
