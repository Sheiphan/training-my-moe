"""Streaming: turning token ids into text a client can read as it is produced (inference spec task 13, Requirement 6).

The engine produces token *ids*. A client wants *text*, a piece at a time, and wants generation to stop at a string
it chose. Both are problems about the edge of what is known so far, because a token is not a unit of text.

**1. A token can end in the middle of a character.** The byte-level BPE (journal 007, 039) works on UTF-8 *bytes*. The
euro sign is three bytes, `E2 82 AC`, and a vocabulary that never merged them has three tokens for it. Decode any one
of the first two alone and the result is not text: Python's `errors="replace"` turns it into U+FFFD, the replacement
character. A server that decodes each token as it arrives sends `�` to the client and the character is lost for good.
`IncrementalDetokenizer` feeds each token's *bytes* to an incremental UTF-8 decoder, which emits a character only once
it is complete and keeps the unfinished bytes. Concatenating everything it emits (plus `flush()`) equals decoding the
whole id sequence at once, byte for byte, for *any* ids, which the tests check on random byte streams. A tokenizer that
cannot give a token's bytes (the Hugging Face one, the character tokenizer) gets the window method instead: decode the
ids since the last clean boundary and hold back while the text ends in U+FFFD.

**2. A stop string can span tokens, and part of it may already be in the stream.** If the stop string is `"\\n\\nUser:"`
the model may produce `"\\n\\n"` in one token and `"User"` in the next. When `"\\n\\n"` arrives it *might* become a stop
string, so showing it would be a mistake if the next token completes the match: the client would have been sent
text it should never see, and a stream cannot be taken back. `StopStringFilter` withholds the longest suffix of the
text so far that is a proper prefix of some stop string. If the next piece completes a match, the held text and the stop
string are dropped; if not, the held text is released. The cost is delay, at most `len(stop) - 1` characters, and only
while the text really looks like a stop string's beginning.

Several stop strings, and chunks that contain more than one match, follow one rule so that the result does not depend on
how the text was cut into pieces: stop at the match that *ends first*, ties to the one that starts first, and show the
text before its start. `reference_truncate` states that rule one character at a time; the filter is tested against it
on random texts cut at random places (math doc 058).

`TokenStream` is the two together, one per request. `AsyncEngine` drives an `Engine` and hands each request an async
iterator of `StreamChunk`. It runs the engine's `step()` on the event loop's own thread: the scheduler is not thread-safe, and
a forward pass therefore blocks other coroutines for its duration. A real server (task 18) would put the engine in one
thread and talk to it through queues; the stream objects here are what it would use.
"""
from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass
from typing import TYPE_CHECKING, AsyncIterator, Sequence

if TYPE_CHECKING:
    from qwenmoe.infer.engine import Engine
    from qwenmoe.infer.request import SamplingParams

REPLACEMENT = "�"


class IncrementalDetokenizer:
    """Token ids in, text out, one token at a time, never emitting half a character."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.by_bytes = hasattr(tokenizer, "token_bytes")
        if self.by_bytes:
            self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        else:
            self._ids: list[int] = []
            self._prefix = 0      # ids[:_prefix] were emitted and end on a clean boundary
            self._read = 0        # ids[:_read] were emitted (the window ids[_prefix:_read] is re-decoded for context)

    def push(self, token_id: int) -> str:
        if self.by_bytes:
            return self._decoder.decode(self.tokenizer.token_bytes(token_id))
        self._ids.append(token_id)
        before = self.tokenizer.decode(self._ids[self._prefix:self._read])
        after = self.tokenizer.decode(self._ids[self._prefix:])
        if len(after) > len(before) and not after.endswith(REPLACEMENT):
            self._prefix, self._read = self._read, len(self._ids)
            return after[len(before):]
        return ""

    def flush(self) -> str:
        """The end of the stream: whatever is unfinished is shown as the replacement character, as `decode` would."""
        if self.by_bytes:
            return self._decoder.decode(b"", final=True)
        before = self.tokenizer.decode(self._ids[self._prefix:self._read])
        after = self.tokenizer.decode(self._ids[self._prefix:])
        self._prefix = self._read = len(self._ids)
        return after[len(before):]


class StopStringFilter:
    """Text in pieces, text out in pieces, stopping at the first stop string and holding back what might become one."""

    def __init__(self, stop_strings: Sequence[str]):
        if not stop_strings or any(s == "" for s in stop_strings):
            raise ValueError("StopStringFilter needs at least one non-empty stop string")
        self.stops = tuple(stop_strings)
        self._held = ""
        self.matched: str | None = None

    @property
    def held(self) -> str:
        return self._held

    def feed(self, text: str) -> tuple[str, bool]:
        """(text safe to show now, whether a stop string was completed). After a stop nothing more is shown."""
        buf = self._held + text
        best: tuple[tuple[int, int], str] | None = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (best is None or (i + len(s), i) < best[0]):       # earliest END, then earliest start
                best = ((i + len(s), i), s)
        if best is not None:
            (_, start), self.matched = best
            self._held = ""
            return buf[:start], True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), hold, -1):             # longest suffix that begins this stop string
                if buf.endswith(s[:k]):
                    hold = k
                    break
        self._held = buf[len(buf) - hold:] if hold else ""
        return buf[:len(buf) - hold], False

    def flush(self) -> str:
        """The stream ended without a match: the held text was ordinary text after all."""
        out, self._held = self._held, ""
        return out


def reference_truncate(text: str, stop_strings: Sequence[str]) -> str:
    """The rule the filter implements, one character at a time: stop at the first position where the text so far ends
    with a stop string (the longest one if several end there) and show what came before that string."""
    for end in range(1, len(text) + 1):
        ending = [s for s in stop_strings if text[:end].endswith(s)]
        if ending:
            return text[:end - max(len(s) for s in ending)]
    return text


class TokenStream:
    """One request's text: detokenize, then filter. `push` takes a token id, `flush` ends the stream."""

    def __init__(self, tokenizer, stop_strings: Sequence[str] = ()):
        self.detokenizer = IncrementalDetokenizer(tokenizer)
        self.filter = StopStringFilter(stop_strings) if stop_strings else None
        self.text = ""                     # everything shown so far
        self.stopped = False               # a stop string completed
        self.closed = False                # flushed or stopped: nothing more will be shown

    @property
    def matched(self) -> str | None:
        return self.filter.matched if self.filter else None

    def _through(self, piece: str) -> tuple[str, bool]:
        out, hit = self.filter.feed(piece) if self.filter else (piece, False)
        self.text += out
        if hit:
            self.stopped = self.closed = True
        return out, hit

    def push(self, token_id: int) -> tuple[str, bool]:
        if self.closed:
            return "", self.stopped
        return self._through(self.detokenizer.push(token_id))

    def flush(self) -> str:
        if self.closed:
            return ""
        out, hit = self._through(self.detokenizer.flush())
        if not hit and self.filter:
            tail = self.filter.flush()
            self.text += tail
            out += tail
        self.closed = True
        return out


@dataclass
class StreamChunk:
    """What `AsyncEngine.generate` yields: new text (possibly empty while text is held back) and, on the last chunk, why it ended."""
    request_id: int
    text: str = ""
    token_id: int | None = None
    finished: bool = False
    reason: str | None = None


class AsyncEngine:
    """An async iterator per request over an `Engine` that was given a tokenizer."""

    def __init__(self, engine: "Engine"):
        if engine.tokenizer is None:
            raise ValueError("AsyncEngine needs an Engine built with a tokenizer (it streams text)")
        self.engine = engine
        self._queues: dict[int, asyncio.Queue] = {}
        self._driver: asyncio.Task | None = None

    async def generate(self, prompt: str | Sequence[int], params: "SamplingParams | None" = None, **kw) -> AsyncIterator[StreamChunk]:
        """Queue a request and yield its chunks as the engine produces them. Leaving the loop early cancels the request."""
        ids = self.engine.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        request = self.engine.add_request(ids, params, **kw)           # may raise QueueFull or ValueError
        queue: asyncio.Queue = asyncio.Queue()
        self._queues[request.id] = queue
        if self._driver is None or self._driver.done():
            self._driver = asyncio.create_task(self._drive())
        finished = False
        try:
            while not finished:
                item = await queue.get()
                if isinstance(item, BaseException):
                    raise item
                finished = item.finished
                yield item
        finally:
            self._queues.pop(request.id, None)
            if not finished:
                self.engine.cancel(request.id)

    async def _drive(self) -> None:
        engine = self.engine
        try:
            while engine.has_unfinished:
                for ev in engine.step():
                    q = self._queues.get(ev.request_id)
                    if q is not None:
                        q.put_nowait(StreamChunk(ev.request_id, ev.text, ev.token_id, ev.finished, ev.reason))
                await asyncio.sleep(0)                                  # let consumers run between iterations
        except BaseException as exc:                                    # a crashed engine must not leave consumers waiting forever
            for q in self._queues.values():
                q.put_nowait(exc)
            if not isinstance(exc, Exception):
                raise
