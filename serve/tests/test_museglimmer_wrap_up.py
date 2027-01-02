from __future__ import annotations

import unittest

from serve.models.museglimmer import END_TEXT, EOM, EOT, MESSAGE, START, MuseGlimmer
from serve.tests.support import merged
from serve.tests.test_museglimmer_dialect import TEMPLATE, WEATHER


class ThinkingWrapUp(unittest.TestCase):
    """Forced thinking closes and bounded reopens with tools or on plain replies without tools."""

    THOUGHT = " to=self" + MESSAGE + "still thinking about the problem here " * 3
    # the model ends the to=user message the server opened and addresses the next one to itself
    REOPEN = EOM + START + "assistant to=self" + MESSAGE

    class GlimmerByteTok:
        """ByteTokenizer extended with Muse Glimmer's framing markers as single token IDs."""

        def __init__(self):
            from serve.models.museglimmer import BOS
            from serve.util.text import ByteTokenizer
            self._inner = ByteTokenizer()
            self._specials = list(ByteTokenizer.SPECIALS) + [BOS, START, MESSAGE, EOM, EOT, END_TEXT]
            self._s2i = {s: 256 + i for i, s in enumerate(self._specials)}
            self._i2s = {256 + i: s for i, s in enumerate(self._specials)}

        def encode(self, text, parse_special=False, plain=None, cuts=None):
            if not parse_special:
                return list(text.encode("utf-8"))
            out, i = [], 0
            markers = sorted(self._s2i, key=len, reverse=True)
            while i < len(text):
                hit = next((m for m in markers if text.startswith(m, i)), None)
                if hit is not None:
                    out.append(self._s2i[hit])
                    i += len(hit)
                else:
                    out.extend(text[i].encode("utf-8"))
                    i += 1
            return out

        def decode(self, ids, skip_special=False):
            buf, out = bytearray(), []
            for t in ids:
                if t in self._i2s:
                    if buf:
                        out.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    if not skip_special:
                        out.append(self._i2s[t])
                elif 0 <= t < 256:
                    buf.append(t)
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
            return "".join(out)

    class ScriptEngine:
        def __init__(self, tok, replies):
            self.tok = tok
            self.replies = list(replies)
            self.prompts = []
            self.max_context = 8192
            self.last = None

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            self.prompts.append(self.tok.decode(ids))
            text = self.replies.pop(0) if self.replies else "done" + EOT
            for t in self.tok.encode(text, parse_special=True)[:max_new]:
                if cancel.is_set():
                    return
                yield t

    def _run(self, replies, tools=None, reasoning_budget=24, max_new=120, wrap_up_mode="model", max_codeblocks=0,
             answer_room=0, thinking=True, grammar=None):
        import threading

        from serve.api.grammar import REQUEST_KEY
        from serve.service import Service
        tok = self.GlimmerByteTok()
        eng = self.ScriptEngine(tok, replies)
        d = MuseGlimmer()
        svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
        svc.reasoning_wrap_up_mode = wrap_up_mode
        svc.thinking_max_codeblocks = max_codeblocks
        svc.answer_room = answer_room
        kwargs = {"reasoning_effort": "high"} if thinking else {"enable_thinking": False}
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], tools,
                                             {"current_date": "2026-01-02", **kwargs}, max_new)
        sampling = {"reasoning_budget_tokens": reasoning_budget} if reasoning_budget else {}
        if grammar:
            sampling[REQUEST_KEY] = grammar
        events, done = [], None
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        return eng.prompts, events, done

    @staticmethod
    def _text(events, kind):
        return "".join(e.text for e in events if e.kind == kind)

    def test_unclosed_user_header_in_thought_gets_a_second_pass(self):
        body = "Think. to=user" + MESSAGE + "Done."
        for tools in (None, WEATHER):
            answer = (" to=user" + MESSAGE if tools else "") + "Final." + EOT
            prompts, events, done = self._run([" to=self" + MESSAGE + body + EOT, answer], tools=tools,
                                              reasoning_budget=0, max_new=300)
            self.assertEqual(len(prompts), 2)
            self.assertEqual(self._text(events, "reasoning"), body)
            self.assertEqual(self._text(events, "content"), "Final.")
            self.assertEqual(done["finish"], "stop")

    def test_budget_without_tools_opens_user_message_model_and_bare(self):
        # Header (" to=self<|message|>") is 9 tokens, so pass 1 consumes 9 header + 21 thought tokens and pass 2
        # finishes the remaining 9 tokens of the 30-token budget before wrapping.
        thought = " to=self" + MESSAGE + "still thinking about the problem here " * 3
        for mode, expect_cue in (("model", True), ("bare", False)):
            with self.subTest(mode=mode):
                prompts, events, done = self._run([thought, "still thinking more", "final answer" + EOT], tools=None,
                                                  reasoning_budget=30, max_new=200, wrap_up_mode=mode)
                self.assertEqual(len(prompts), 3)
                lead = MuseGlimmer.reasoning_wrap_up if expect_cue else MuseGlimmer.reasoning_close
                self.assertTrue(prompts[2].endswith(lead + " to=user" + MESSAGE))
                self.assertEqual(done["finish"], "stop")
                content = "".join(e.text for e in events if e.kind == "content")
                self.assertEqual(content, "final answer")

    def test_headerless_text_after_reasoning_still_gets_an_answer(self):
        plan = " to=self" + MESSAGE + "Plan." + EOM
        # Without tools the server opens the message to the user itself.
        for tools, answer in ((None, "Done."), (WEATHER, " to=user" + MESSAGE + "Done.")):
            for text in ("It is 4.", "More thought. " * 40):
                with self.subTest(tools=bool(tools), length=len(text)):
                    prompts, events, done = self._run([plan + text + EOT, answer + EOT],
                                                      tools=tools, reasoning_budget=0, max_new=2000)
                    self.assertEqual(len(prompts), 2)
                    self.assertEqual(self._text(events, "reasoning").strip(), ("Plan." + text).strip())
                    self.assertEqual(self._text(events, "content"), "Done.")
                    self.assertEqual(done["finish"], "stop")

    def test_answer_after_reasoning_needs_no_second_pass(self):
        plan = " to=self" + MESSAGE + "Plan." + EOM
        for header in (START + "assistant to=user" + MESSAGE, " to=user" + MESSAGE):
            with self.subTest(header=header):
                prompts, events, done = self._run([plan + header + "Done." + EOT], reasoning_budget=0)
                self.assertEqual(len(prompts), 1)
                self.assertEqual((self._text(events, "reasoning"), self._text(events, "content")), ("Plan.", "Done."))
                self.assertEqual(done["finish"], "stop")

    def test_budget_with_tools_allows_tool_call(self):
        thought = " to=self" + MESSAGE + "thinking about calling weather " * 3
        call = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        prompts, events, done = self._run([thought, "more thought", call], tools=WEATHER,
                                          reasoning_budget=30, max_new=300)
        self.assertEqual(len(prompts), 3)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up))
        self.assertFalse(prompts[2].endswith(" to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_budget_with_tools_catches_reopened_self_thinking(self):
        thought = " to=self" + MESSAGE + "thinking about calling weather " * 3
        reopen = " to=self" + MESSAGE + "endless second thought"
        prompts, events, done = self._run([thought, "more thought", reopen, "direct answer" + EOT], tools=WEATHER,
                                          reasoning_budget=30, max_new=300)
        self.assertEqual(len(prompts), 4)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up))
        self.assertTrue(prompts[3].endswith(" to=self" + MESSAGE + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        self.assertNotIn("endless second thought", reasoning)
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(content, "direct answer")

    def test_thinking_max_codeblocks_wraps_museglimmer_reasoning(self):
        fenced = " to=self" + MESSAGE + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
        prompts, events, done = self._run([fenced, "answer" + EOT], tools=None, reasoning_budget=0,
                                          max_new=200, max_codeblocks=2)
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith(MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer")

        reopen = " to=self" + MESSAGE + "still looping"
        prompts_t, events_t, done_t = self._run([fenced, reopen, "answer" + EOT], tools=WEATHER, reasoning_budget=0,
                                                max_new=240, max_codeblocks=2)
        self.assertEqual(len(prompts_t), 3)
        self.assertTrue(prompts_t[2].endswith(MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done_t["finish"], "stop")
        self.assertNotIn("still looping", "".join(e.text for e in events_t if e.kind == "reasoning"))
        self.assertEqual("".join(e.text for e in events_t if e.kind == "content"), "answer")

    def test_budget_without_tools_catches_reopened_self_thinking(self):
        prompts, events, done = self._run(
            [self.THOUGHT, "still thinking more", self.REOPEN + "endless second thought " * 30, "direct answer" + EOT],
            tools=None, reasoning_budget=30, max_new=300)
        self.assertEqual(self._text(events, "content"), "direct answer")
        self.assertNotIn("endless second thought", self._text(events, "reasoning"))
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reasoning_wrap_up"], "budget")
        self.assertEqual(len(prompts), 4)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up + " to=user" + MESSAGE))
        self.assertTrue(prompts[3].endswith(self.REOPEN + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))

    def test_without_tools_a_grammar_can_reach_the_models_own_answer_header(self):
        header = EOM + START + "assistant to="
        for recipient in ("self", "commentary"):
            with self.subTest(recipient=recipient):
                reply = (header + recipient + MESSAGE + "Checking." + header + "user" + MESSAGE
                         + '{"n": 5}' + EOT)
                _, events, done = self._run([self.THOUGHT, "still thinking more", reply],
                                            reasoning_budget=30, max_new=300, grammar={"kind": "json_object"})
                self.assertIn("Checking.", self._text(events, "reasoning"))
                self.assertEqual(self._text(events, "content"), '{"n": 5}')
                self.assertEqual(done["finish"], "stop")

    def test_reopened_self_thinking_is_closed_twice_at_most(self):
        from serve.api.grammar import grammar_spec
        last = self.REOPEN + "third thought" + EOM + START + "assistant to=user" + MESSAGE + "late answer" + EOT
        for tools in (None, WEATHER):
            with self.subTest(tools=bool(tools)):
                # with tools the close leaves the next message's header open: the model writes the recipient at once
                first = " to=self" + MESSAGE if tools else self.REOPEN
                prompts, events, done = self._run(
                    [self.THOUGHT, "still thinking more", first + "second thought", self.REOPEN + "another thought", last],
                    tools=tools, reasoning_budget=30, max_new=400, grammar=grammar_spec(True, tools, None, tools, None))
                reasoning = self._text(events, "reasoning")
                self.assertNotIn("second thought", reasoning)
                self.assertNotIn("another thought", reasoning)
                self.assertIn("third thought", reasoning)
                self.assertEqual(self._text(events, "content"), "late answer")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 5)

    def test_reopened_self_thinking_after_answer_text_is_closed_and_the_answer_goes_on(self):
        for said in (" ", "First part. "):
            with self.subTest(said=said):
                prompts, events, done = self._run(
                    [self.THOUGHT, "still thinking more", said + self.REOPEN + "endless second thought " * 30,
                     "the rest" + EOT], tools=None, reasoning_budget=30, max_new=300)
                self.assertEqual(self._text(events, "content"), said + "the rest")
                kinds = [e.kind for e in events if e.kind in ("reasoning", "content")]
                self.assertNotIn("reasoning", kinds[kinds.index("content"):])   # no thinking after the text sent
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 4)

    def test_loop_or_turn_end_close_without_tools_catches_reopened_self_thinking(self):
        fenced = " to=self" + MESSAGE + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
        ended = " to=self" + MESSAGE + "hmm" + EOT
        for label, first, more in (("code blocks", fenced, {"max_codeblocks": 2}), ("turn end", ended, {}),
                                   ("turn end, thinking requested off", ended, {"thinking": False})):
            with self.subTest(close=label):
                prompts, events, done = self._run(
                    [first, self.REOPEN + "endless second thought " * 30, "answer" + EOT], tools=None,
                    reasoning_budget=0, max_new=300, **more)
                self.assertEqual(self._text(events, "content"), "answer")
                self.assertNotIn("endless second thought", self._text(events, "reasoning"))
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(done["reasoning_wrap_up"], "loop")
                self.assertEqual(len(prompts), 3)
                self.assertTrue(prompts[2].endswith(self.REOPEN + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))

    def test_a_second_self_message_is_left_alone_while_the_server_has_not_closed_the_thinking(self):
        reply = (" to=self" + MESSAGE + "first thought" + self.REOPEN + "second thought" + EOM + START
                 + "assistant to=user" + MESSAGE + "answer" + EOT)
        for budget in (0, 200):
            with self.subTest(budget=budget):
                prompts, events, done = self._run([reply], tools=None, reasoning_budget=budget, max_new=300)
                self.assertEqual(self._text(events, "reasoning"), "first thoughtsecond thought")
                self.assertEqual(self._text(events, "content"), "answer")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 1)

    def test_commentary_and_user_split_into_distinct_responses_phases(self):
        from serve.api.response_events import Assembler
        from serve.tool_calls import Event

        reply = (" to=self" + MESSAGE + "plan" + EOM
                 + START + "assistant to=commentary" + MESSAGE + '::browser-complete{title="Checked"}' + EOM
                 + START + "assistant to=user" + MESSAGE + "All checks passed." + EOT)
        prompts, events, done = self._run([reply], tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(done["finish"], "stop")

        asm = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
        for ev in events:
            asm.feed(ev)
        asm.close()
        msgs = [it for it in asm.snapshot()["output"] if it["type"] == "message"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual((msgs[0]["phase"], msgs[0]["content"][0]["text"]),
                         ("commentary", '::browser-complete{title="Checked"}'))
        self.assertEqual((msgs[1]["phase"], msgs[1]["content"][0]["text"]),
                         ("final_answer", "All checks passed."))

        # Non-Glimmer models emit Event.phase=None and must not gain a "phase" key.
        plain = Assembler({}, "qwen4", 10, {}, False)
        plain.feed(Event("content", "hello"))
        plain.close()
        self.assertNotIn("phase", plain.snapshot()["output"][0])

    def test_premature_eot_after_commentary_continues_once_into_user_answer(self):
        from serve.api.response_events import Assembler

        cases = (
            ("unclosed commentary", ' to=commentary' + MESSAGE + '::browser-complete{title="Done"}' + EOT),
            ("closed commentary + EOT", ' to=commentary' + MESSAGE + '::browser-complete{title="Done"}' + EOM + EOT),
            ("short buffered commentary", " to=commentary" + MESSAGE + "Ok." + EOT),
        )
        for label, first in cases:
            with self.subTest(case=label):
                prompts, events, done = self._run(
                    [first, "Final summary." + EOT], tools=WEATHER, reasoning_budget=0, max_new=300)
                self.assertEqual(len(prompts), 2)
                self.assertTrue(prompts[1].endswith(" to=user" + MESSAGE))
                self.assertEqual(done["finish"], "stop")
                asm = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
                for ev in events:
                    asm.feed(ev)
                asm.close()
                msgs = [it for it in asm.snapshot()["output"] if it["type"] == "message"]
                self.assertEqual(len(msgs), 2)
                self.assertEqual(msgs[0]["phase"], "commentary")
                self.assertEqual((msgs[1]["phase"], msgs[1]["content"][0]["text"]),
                                 ("final_answer", "Final summary."))

    def test_commentary_continuation_is_bounded_and_skipped_after_tool_call(self):
        # 1. If the model still ends in commentary on the second pass, do not loop forever.
        loop_reply = " to=commentary" + MESSAGE + "Still working" + EOT
        prompts, _, done = self._run([loop_reply, EOM + START + "assistant" + loop_reply],
                                     tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(done["finish"], "stop")

        # 2. Commentary followed by a tool call is a normal tool-calling turn, never continued.
        call_reply = (" to=commentary" + MESSAGE + "Checking weather." + EOM
                      + START + "assistant to=get_weather" + MESSAGE
                      + '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                      + '<atem:parameter name="city">Paris</atem:parameter>\n'
                      + '</atem:invoke>\n</atem:function_calls>' + EOT)
        prompts2, events2, done2 = self._run([call_reply], tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts2), 1)
        self.assertEqual(done2["finish"], "stop")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events2))

    def test_final_channel_routes_to_final_answer_unless_declared_as_tool(self):
        from serve.api.response_events import Assembler

        # Responses clients (e.g. Codex) instruct models to answer on the `final` channel.
        reply = (" to=self" + MESSAGE + "plan" + EOM
                 + START + "assistant to=commentary" + MESSAGE + '::browser-complete{title="Checked"}' + EOM
                 + START + "assistant to=final" + MESSAGE + "All checks passed." + EOT)
        prompts, events, done = self._run([reply], tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(done["finish"], "stop")
        asm = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
        for ev in events:
            asm.feed(ev)
        asm.close()
        msgs = [it for it in asm.snapshot()["output"] if it["type"] == "message"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual((msgs[0]["phase"], msgs[0]["content"][0]["text"]),
                         ("commentary", '::browser-complete{title="Checked"}'))
        self.assertEqual((msgs[1]["phase"], msgs[1]["content"][0]["text"]),
                         ("final_answer", "All checks passed."))

        # If a tool is literally named `final`, keep tool-call parsing intact.
        final_tool = [{"name": "final", "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}]
        call_reply = (" to=final" + MESSAGE
                      + '<atem:function_calls>\n<atem:invoke name="final">\n'
                      + '<atem:parameter name="ok">true</atem:parameter>\n'
                      + '</atem:invoke>\n</atem:function_calls>' + EOT)
        _, events2, done2 = self._run([call_reply], tools=final_tool, reasoning_budget=0, max_new=300)
        self.assertEqual(done2["finish"], "stop")
        self.assertIn(("call", "final", {"ok": True}), merged(events2))

    def test_plain_text_to_unknown_or_tool_recipient_survives_stop_token_finish(self):
        from serve.models.museglimmer import GlimmerParser
        from serve.tests.test_museglimmer_dialect import written

        # Service breaks on stop_ids (EOT) and calls parser.finish(capped=False) without feeding EOT.
        reply = " to=self" + MESSAGE + "plan" + EOM + START + "assistant to=unknown_chan" + MESSAGE + "Fallback text." + EOT
        _, events, done = self._run([reply], tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(self._text(events, "content"), "Fallback text.")

        # Direct parser check for both stream_tools modes: plain text flushes on uncapped finish,
        # while capped finish or partial `<atem:` markup stays suppressed.
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                p = GlimmerParser(True, WEATHER, stream_tools=stream_tools)
                evs = p.feed(written(" to=unknown_chan" + MESSAGE + "Fallback text.")) + p.finish(capped=False)
                self.assertEqual([(e.kind, e.phase, e.text) for e in evs], [("content", "final_answer", "Fallback text.")])

                p_cap = GlimmerParser(True, WEATHER, stream_tools=stream_tools)
                self.assertEqual(p_cap.feed(written(" to=unknown_chan" + MESSAGE + "Fallback text.")) + p_cap.finish(capped=True), [])

                p_cut = GlimmerParser(True, WEATHER, stream_tools=stream_tools)
                self.assertEqual(p_cut.feed(written(" to=get_weather" + MESSAGE + "<atem:func")) + p_cut.finish(capped=False), [])

    def test_commentary_followed_by_tool_recipient_plain_text_splits_phases(self):
        from serve.api.response_events import Assembler
        from serve.models.museglimmer import GlimmerParser
        from serve.tests.test_museglimmer_dialect import written

        text = (" to=commentary" + MESSAGE + "Checking." + EOM + START
                + "assistant to=get_weather" + MESSAGE + "Plain text." + EOM + EOT)
        # Through ThinkingWrapUp + Assembler (streaming path via _end_message)
        prompts, events, done = self._run([text], tools=WEATHER, reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(done["finish"], "stop")
        asm = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
        for ev in events:
            asm.feed(ev)
        asm.close()
        msgs = [it for it in asm.snapshot()["output"] if it["type"] == "message"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual((msgs[0]["phase"], msgs[0]["content"][0]["text"]), ("commentary", "Checking."))
        self.assertEqual((msgs[1]["phase"], msgs[1]["content"][0]["text"]), ("final_answer", "Plain text."))

        # Non-streaming path via _emit_calls as well as streaming via _end_message
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                p = GlimmerParser(True, WEATHER, stream_tools=stream_tools)
                evs = p.feed(written(text)) + p.finish()
                asm2 = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
                for ev in evs:
                    asm2.feed(ev)
                asm2.close()
                msgs2 = [it for it in asm2.snapshot()["output"] if it["type"] == "message"]
                self.assertEqual(len(msgs2), 2)
                self.assertEqual((msgs2[0]["phase"], msgs2[0]["content"][0]["text"]), ("commentary", "Checking."))
                self.assertEqual((msgs2[1]["phase"], msgs2[1]["content"][0]["text"]), ("final_answer", "Plain text."))

    def test_omitted_message_marker_after_commentary_header_splits_and_continues(self):
        from serve.api.response_events import Assembler
        from serve.models.museglimmer import GlimmerParser
        from serve.tests.test_museglimmer_dialect import written

        # Real-world failure mode: model writes `to=commentary::browser-complete{...}` omitting `<|message|>`.
        first = (
            " to=self" + MESSAGE + "plan" + EOM + START
            + 'assistant to=commentary::browser-complete{title="Verified browser search result"}' + EOT
        )
        prompts, events, done = self._run([first, "Final browser summary." + EOT], tools=WEATHER,
                                          reasoning_budget=0, max_new=300)
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith(EOM + START + "assistant to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        asm = Assembler({}, "muse-glimmer-1.5-30b", 10, {}, False)
        for ev in events:
            asm.feed(ev)
        asm.close()
        msgs = [it for it in asm.snapshot()["output"] if it["type"] == "message"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual((msgs[0]["phase"], msgs[0]["content"][0]["text"]),
                         ("commentary", '::browser-complete{title="Verified browser search result"}'))
        self.assertEqual((msgs[1]["phase"], msgs[1]["content"][0]["text"]),
                         ("final_answer", "Final browser summary."))

        # Tools whose names share a prefix with built-in channels must still parse as tool calls.
        prefixed = [{"name": "commentary_helper", "parameters": {"type": "object", "properties": {}}}]
        call_reply = (
            " to=commentary_helper" + MESSAGE
            + '<atem:function_calls>\n<atem:invoke name="commentary_helper"></atem:invoke>\n</atem:function_calls>'
            + EOT
        )
        p = GlimmerParser(True, prefixed)
        evs = []
        for ch in written(call_reply):
            evs += p.feed(ch)
        evs += p.finish()
        self.assertIn(("call", "commentary_helper", {}), merged(evs))


if __name__ == "__main__":
    unittest.main()
