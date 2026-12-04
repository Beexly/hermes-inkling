"""Offline tests for the shim: no network, no GPU. Run: py -m unittest -v test_shim"""

import http.client
import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

import inkling_prompt
import shim
from inkling import InklingError
from shim import SnapshotForwarder, friendly_error


def run_forwarder(snaps):
    f = SnapshotForwarder()
    out = [f.feed(s) for s in snaps]
    flush, final, call = f.finish()
    return out, flush, final, call, f


class ForwarderTests(unittest.TestCase):
    def test_cumulative_snapshots_emit_only_suffix(self):
        out, flush, final, call, f = run_forwarder(["1", "1\n2", "1\n2\n3"])
        self.assertEqual("".join(out) + flush, "1\n2\n3")
        self.assertEqual(out, ["1", "\n2", "\n3"])
        self.assertIsNone(call)

    def test_placeholder_is_ignored(self):
        out, flush, final, call, f = run_forwarder(["…", "…", "Hi", "Hi there"])
        self.assertEqual("".join(out) + flush, "Hi there")
        self.assertEqual(f.chunks, 2)

    def test_leaked_thinking_then_clean_final_is_not_duplicated(self):
        # Real pattern captured from the Space: thinking text (markers stripped)
        # grows with the answer appended, then the final snapshot is the answer alone.
        snaps = [
            "The user just",
            'The user just says "Say OK". Simple.',
            'The user just says "Say OK". Simple. Reply with plain textOK',
            "OK",
        ]
        out, flush, final, call, f = run_forwarder(snaps)
        streamed = "".join(out) + flush
        self.assertEqual(streamed, 'The user just says "Say OK". Simple. Reply with plain textOK')
        self.assertEqual(streamed.count("OK"), 2)  # one in the quote, one answer: no second copy
        self.assertEqual(final, "OK")

    def test_true_divergence_keeps_new_text(self):
        out, flush, final, call, f = run_forwarder(["draft one", "completely different"])
        self.assertEqual("".join(out), "draft one\n\ncompletely different")

    def test_tool_call_is_held_and_not_streamed_as_text(self):
        call_json = '{"tool_call": {"name": "terminal", "arguments": {"command": "ls"}}}'
        snaps = [call_json[:10], call_json[:30], call_json]
        out, flush, final, call, f = run_forwarder(snaps)
        self.assertEqual("".join(out) + flush, "")
        self.assertEqual(call, {"name": "terminal", "arguments": {"command": "ls"}})

    def test_held_prefix_is_fully_flushed_when_it_turns_out_to_be_prose(self):
        # Regression: the old code flushed only the last delta and lost the held start.
        prose = "{" + "x" * (shim.HOLD_LIMIT + 50)
        snaps = ["{", "{" + "x" * 500, prose]
        out, flush, final, call, f = run_forwarder(snaps)
        self.assertEqual("".join(out) + flush, prose)

    def test_short_json_that_is_not_a_tool_call_is_flushed_at_end(self):
        out, flush, final, call, f = run_forwarder(['{"answer": 42}'])
        self.assertEqual("".join(out) + flush, '{"answer": 42}')
        self.assertIsNone(call)


class PromptBudgetTests(unittest.TestCase):
    def test_skills_index_dropped_and_system_capped(self):
        skills = "<available_skills>\n" + ("  - skill-x: does a thing\n" * 3000) + "</available_skills>"
        system = "You are Hermes.\n" + skills + "\nEnvironment: Windows, cwd C:/Users/Garrett"
        stats = {}
        sp, up = inkling_prompt.build_messages(
            [{"role": "system", "content": system}, {"role": "user", "content": "Say OK"}], None, stats
        )
        self.assertIn("[skills index omitted]", sp)
        self.assertNotIn("skill-x", sp)
        self.assertLess(len(sp), 7000)
        self.assertIn("Environment: Windows", sp)  # tail survives
        self.assertEqual(up, "USER: Say OK")
        self.assertGreater(stats["system_before"], 70000)

    def test_clip_keeps_head_and_tail_within_limit(self):
        text = "H" * 5000 + "T" * 5000
        out = inkling_prompt.clip(text, 1000)
        self.assertLessEqual(len(out), 1000)
        self.assertTrue(out.startswith("H") and out.endswith("T"))
        self.assertIn("trimmed", out)

    def test_old_turns_dropped_latest_kept(self):
        msgs = []
        for i in range(40):
            msgs.append({"role": "user", "content": f"question {i} " + "q" * 800})
            msgs.append({"role": "assistant", "content": f"answer {i} " + "a" * 800})
        msgs.append({"role": "user", "content": "final question"})
        sp, up = inkling_prompt.build_messages(msgs)
        self.assertLessEqual(len(up), 12000 + 200)
        self.assertTrue(up.rstrip().endswith("USER: final question"))
        self.assertIn("earlier message(s) omitted", up)

    def test_tool_results_and_descriptions_clipped(self):
        msgs = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "R" * 20000},
        ]
        tools = [{"type": "function", "function": {"name": f"tool{i}", "description": "d " * 500}} for i in range(5)]
        sp, up = inkling_prompt.build_messages(msgs, tools)
        self.assertLess(len(up), 4000)
        self.assertIn("tool0", sp)
        self.assertLess(sp.count("d d d"), 200)

    def test_tool_listing_falls_back_to_names_over_budget(self):
        tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": "x" * 150}} for i in range(100)]
        sp, _ = inkling_prompt.build_messages([{"role": "user", "content": "hi"}], tools)
        self.assertIn("- tool_99", sp)
        self.assertNotIn("xxxxxxxx", sp)


class ErrorTextTests(unittest.TestCase):
    def test_quota_message_carries_reset_time(self):
        msg = friendly_error("ZeroGPU quota exhausted ... Try again in 19:27:54. Add credits")
        self.assertIn("19:27:54", msg)
        self.assertTrue(msg.startswith("[hermes-inkling]"))

    def test_space_down_message(self):
        msg = friendly_error("RuntimeError: x did not become ready within 45s (last error: HTTP Error 503)")
        self.assertIn("paused or still starting", msg)


class FakeSpace:
    """Replaces shim.iter_chat; yields snapshots with a delay between them."""

    def __init__(self, snaps=None, delay=0.15, exc=None):
        self.snaps, self.delay, self.exc = snaps or [], delay, exc
        self.calls = []

    def __call__(self, message, **kw):
        self.calls.append((message, kw))
        if self.exc:
            raise self.exc
        for s in self.snaps:
            time.sleep(self.delay)
            yield s


class HttpStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), shim.Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls._orig = shim.iter_chat

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        shim.iter_chat = cls._orig

    def post_stream(self, fake, content="Count from 1 to 5", extra=None):
        shim.iter_chat = fake
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        payload = {"model": "inkling", "stream": True, "messages": [{"role": "user", "content": content}]}
        payload.update(extra or {})
        t0 = time.time()
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        lines, times = [], []
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode().rstrip("\r\n")
            if line:
                lines.append(line)
                times.append(time.time() - t0)
        conn.close()
        return resp, lines, times

    def test_first_line_is_prefixed_object_and_text_trickles(self):
        fake = FakeSpace(["1", "1\n2", "1\n2\n3", "1\n2\n3\n4", "1\n2\n3\n4\n5"])
        resp, lines, times = self.post_stream(fake)
        self.assertEqual(resp.status, 200)
        self.assertTrue(lines[0].startswith('data: {"object": "chat.completion.chunk"'), lines[0])
        frames = [json.loads(l[6:]) for l in lines if l.startswith("data: {")]
        deltas = [f["choices"][0]["delta"].get("content") for f in frames if f["choices"][0]["delta"].get("content")]
        self.assertGreaterEqual(len(deltas), 5)
        self.assertEqual("".join(deltas), "1\n2\n3\n4\n5")
        self.assertEqual(lines[-1], "data: [DONE]")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        content_times = [t for t, l in zip(times, lines) if '"content"' in l]
        self.assertGreater(content_times[-1] - content_times[0], 0.4)  # arrived over time, not as one block
        self.assertTrue(all(f["object"] == "chat.completion.chunk" and f["id"] == frames[0]["id"] for f in frames))

    def test_thinking_leak_not_duplicated_over_http(self):
        fake = FakeSpace(["Thinking about it.", "Thinking about it. Sure thingDone.", "Done."], delay=0.05)
        _, lines, _ = self.post_stream(fake)
        frames = [json.loads(l[6:]) for l in lines if l.startswith("data: {")]
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        self.assertEqual(text.count("Done."), 1)

    def test_tool_call_streams_as_tool_calls_only(self):
        call = '{"tool_call": {"name": "terminal", "arguments": {"command": "ls"}}}'
        fake = FakeSpace([call[:15], call[:40], call], delay=0.05)
        _, lines, _ = self.post_stream(fake)
        frames = [json.loads(l[6:]) for l in lines if l.startswith("data: {")]
        self.assertFalse(any(f["choices"][0]["delta"].get("content") for f in frames))
        tool_frames = [f for f in frames if f["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(len(tool_frames), 1)
        tc = tool_frames[0]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "terminal")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"command": "ls"})
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_quota_error_is_a_readable_message_not_an_sse_error(self):
        fake = FakeSpace(exc=InklingError("ZeroGPU quota exhausted ... Try again in 19:27:54. Add credits"))
        resp, lines, _ = self.post_stream(fake)
        self.assertEqual(resp.status, 200)
        self.assertFalse(any('"error"' in l for l in lines))
        frames = [json.loads(l[6:]) for l in lines if l.startswith("data: {")]
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        self.assertIn("19:27:54", text)
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(lines[-1], "data: [DONE]")
        self.assertEqual(len(fake.calls), 1)  # no retry storm on a refused call

    def test_client_effort_ignored_by_default(self):
        fake = FakeSpace(["ok"], delay=0.01)
        shim.iter_chat = fake
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        payload = {"model": "inkling", "stream": True, "reasoning_effort": "high",
                   "messages": [{"role": "user", "content": "hi"}]}
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        conn.getresponse().read()
        conn.close()
        self.assertEqual(fake.calls[0][1]["reasoning_effort"], shim.DEFAULT_EFFORT)
        self.assertNotEqual(shim.DEFAULT_EFFORT, "high")

    def test_reasoning_effort_passthrough_and_prompt_trim(self):
        shim.CLIENT_EFFORT = True
        self.addCleanup(setattr, shim, "CLIENT_EFFORT", False)
        fake = FakeSpace(["ok"], delay=0.01)
        big = "<available_skills>" + "s" * 50000 + "</available_skills>"
        shim.iter_chat = fake
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        payload = {
            "model": "inkling", "stream": True, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": big}, {"role": "user", "content": "hi"}],
        }
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        conn.getresponse().read()
        conn.close()
        message, kw = fake.calls[0]
        self.assertEqual(kw["reasoning_effort"], "none")
        self.assertLess(len(kw["system_prompt"]), 7000)

    def test_unknown_post_body_is_drained_on_keepalive_connection(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/api/show", '{"name":"inkling"}', {"Content-Type": "application/json"})
        r1 = conn.getresponse()
        r1.read()
        self.assertEqual(r1.status, 404)
        conn.request("GET", "/health")  # same connection: must parse cleanly
        r2 = conn.getresponse()
        self.assertEqual(r2.status, 200)
        self.assertTrue(json.loads(r2.read())["ok"])
        conn.close()

    def test_models_advertises_context_length(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/v1/models")
        data = json.loads(conn.getresponse().read())
        self.assertEqual(data["data"][0]["context_length"], shim.CONTEXT_LENGTH)
        conn.close()


if __name__ == "__main__":
    unittest.main()
