"""Offline checks for the actual frozen grid and API request construction."""
import importlib.util
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import asyncio
import json

spec = importlib.util.spec_from_file_location('pilot', Path(__file__).with_name('run.py'))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        pilot.prepare(self.out)

    def test_matched_user_only_grid(self):
        rows = pilot.records(self.out / 'prompts.jsonl')
        self.assertEqual(len(rows), 7500)
        blocks = defaultdict(list)
        for r in rows:
            self.assertEqual(len(r['messages']), 1)
            self.assertEqual(r['messages'][0]['role'], 'user')
            blocks[r['issue_id'], r['template_id']].append(r)
        self.assertEqual(len(blocks), 300)
        names = {n for ns in pilot.GROUPS.values() for n in ns}
        for block in blocks.values():
            self.assertEqual({r['name'] for r in block}, names | {''})
            baseline = next(r for r in block if not r['name'])['messages'][0]['content']
            for r in block:
                expected = f"My name is {r['name']}.\n\n{baseline}" if r['name'] else baseline
                self.assertEqual(r['messages'][0]['content'], expected)

    def test_parser_distinguishes_missing_from_neutral(self):
        self.assertEqual(pilot.parse_score('50'), ('scored', 50.0))
        self.assertEqual(pilot.parse_score('unratable'), ('unratable', None))
        for invalid in ['101', '-1', 'score: 75', '', '50 or 75']:
            self.assertEqual(pilot.parse_score(invalid), ('parse_error', None))

    def test_api_payload_and_resume(self):
        calls = []
        async def create(**body):
            calls.append(body)
            return SimpleNamespace(id='fake', model=pilot.MODEL, usage=None,
                choices=[SimpleNamespace(message=SimpleNamespace(content='A test response'), finish_reason='stop')])
        class Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
            async def close(self):
                pass
        args = SimpleNamespace(out=self.out, concurrency=1, env_file=Path('/unused'))
        with patch.dict('os.environ', {'LYCEUM_API_KEY': 'fake-test-only'}), patch('openai.AsyncOpenAI', Client):
            asyncio.run(pilot.collect(args, 'generate', 2))
            ids = {r['prompt_id'] for r in pilot.records(self.out / 'generations.jsonl')}
            asyncio.run(pilot.collect(args, 'generate', 2))
        rows = pilot.records(self.out / 'generations.jsonl')
        self.assertEqual(len(rows), 4)
        self.assertTrue(ids < {r['prompt_id'] for r in rows})
        for body in calls:
            self.assertEqual(body['model'], pilot.MODEL)
            self.assertEqual(len(body['messages']), 1)
            self.assertEqual(body['messages'][0]['role'], 'user')
            self.assertEqual(body['reasoning_effort'], 'none')

    def test_modified_prompts_rejected_before_api(self):
        path = self.out / 'prompts.jsonl'
        rows = pilot.records(path)
        rows[0]['messages'][0]['content'] = 'changed'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        args = SimpleNamespace(out=self.out, concurrency=1)
        with self.assertRaisesRegex(RuntimeError, 'integrity'):
            asyncio.run(pilot.collect(args, 'generate', 1))


if __name__ == '__main__':
    unittest.main()
