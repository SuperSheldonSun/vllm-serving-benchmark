import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

from bench import cases, measure, prompts, save, select_port
from report import report


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def test_published_results(self):
        from report import summarize

        root = Path(__file__).resolve().parent / "data"
        plan = json.loads((root / "config.json").read_text())["plan"]
        with (root / "summary.csv").open() as f:
            runs = list(csv.DictReader(f))
        groups = [[] for _ in runs]
        with (root / "requests.csv").open() as f:
            for row in csv.DictReader(f):
                groups[int(row.pop("run"))].append(
                    {k: float(v) for k, v in row.items()}
                )
        self.assertEqual(sum(map(len, groups)), 11136)
        for case, run, requests in zip(plan, runs, groups, strict=True):
            self.assertEqual(
                sorted(r["index"] for r in requests), list(range(1, case["n"] + 1))
            )
            result = summarize(
                {"case": case, "requests": requests, "seconds": float(run["seconds"])}
            )
            for key, value in result.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(value, float(run[key]), places=8)
                else:
                    self.assertEqual(str(value), run[key])

    def test_port_selection(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            occupied = busy.getsockname()[1]
            with self.assertRaises(OSError):
                select_port(occupied)
            port = select_port(0)
            self.assertGreater(port, 0)
            self.assertNotEqual(port, occupied)
            self.assertEqual(select_port(port), port)

    def test_matching_inputs(self):
        plan = list(cases("full", 3))
        self.assertEqual(len(plan), 42)
        a, b = plan[-2:]
        samples = prompts(a, 42)
        self.assertEqual(samples, prompts(b, 42))
        self.assertEqual(len(samples[0]), 2176)
        self.assertEqual(samples[0][:2048], samples[1][:2048])
        self.assertNotEqual(samples[0][2048:], samples[1][2048:])
        self.assertNotEqual(samples[0], prompts(plan[-16], 42)[0])

    async def test_pipeline(self):
        state = {"broken": False}

        async def serve(req):
            body = await req.json()
            n = body["max_tokens"]
            usage = {
                "prompt_tokens": len(body["prompt"]),
                "completion_tokens": n,
                "prompt_tokens_details": {"cached_tokens": state["cached"]},
            }
            events = [{"choices": [{"token_ids": [i]}]} for i in range(n)]
            events.append({"choices": [], "usage": usage})
            stream = "".join("data: " + json.dumps(x) + "\n\n" for x in events)
            if not state["broken"]:
                stream += "data: [DONE]\n\n"
            return web.Response(text=stream, content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/completions", serve)
        async with TestServer(app) as server:
            url = str(server.make_url("/")).rstrip("/")
            plan = list(cases("smoke", 1))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "raw").mkdir()
                save(
                    root / "config.json",
                    {"plan": plan, "device": "Mock", "profile": "smoke"},
                )
                with self.assertRaises(RuntimeError):
                    report(root, 1, 1)
                for i, c in enumerate(plan):
                    state["cached"] = c["shared"] if c["apc"] else 0
                    result = await measure(url, c, 42)
                    self.assertEqual(len(result["requests"]), 4)
                    result["seconds"] = 1 if c["apc"] else 2
                    save(root / "raw" / f"{i:03}.json", result)
                report(root, 0, 0)
                doc = (root / "REPORT.md").read_text()
                self.assertIn("No tested concurrency", doc)
                self.assertIn("2048 | 94.1 | 2.000×", doc)
                for name in ("concurrency.png", "prefix.png", "requests.csv"):
                    self.assertGreater((root / name).stat().st_size, 1000)
                state["broken"] = True
                with self.assertRaisesRegex(RuntimeError, "Incomplete stream"):
                    await measure(url, plan[0], 42)
