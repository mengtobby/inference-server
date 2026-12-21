"""Incremental decoding with stop-string and UTF-8 boundary buffering."""

from collections.abc import Sequence

from forkserve.model.tokenizer import Tokenizer


class IncrementalDetokenizer:
    """Keep undecided text private until it cannot complete a stop string."""

    def __init__(self, tokenizer: Tokenizer, stops: Sequence[str] = ()):
        if any(not isinstance(stop, str) or not stop for stop in stops):
            raise ValueError("stop strings must be nonempty strings")
        self._tokenizer = tokenizer
        self._stops = tuple(stops)
        self._tokens: list[int] = []
        self._emitted = 0
        self.stopped = False
        self._finished = False

    def push(self, token: int) -> str:
        """Decode a token and return only text that cannot later be a stop."""
        if self.stopped or self._finished:
            return ""
        self._tokens.append(token)
        text = self._tokenizer.decode(self._tokens)
        remainder = text[self._emitted :]
        matches = [remainder.rstrip("\ufffd").find(stop) for stop in self._stops]
        matches = [position for position in matches if position >= 0]
        if matches:
            self.stopped = True
            return remainder[: min(matches)]
        hold = 0
        for stop in self._stops:
            for size in range(1, min(len(stop) - 1, len(remainder)) + 1):
                if remainder.endswith(stop[:size]):
                    hold = max(hold, size)
        safe = len(remainder) - hold
        while safe > 0 and remainder[safe - 1] == "\ufffd":
            safe -= 1
        result = remainder[:safe]
        self._emitted += safe
        self._trim(text)
        return result

    def _trim(self, text: str) -> None:
        # At most four byte tokens can belong to one UTF-8 character.
        while len(self._tokens) > 1:
            for count in range(1, min(4, len(self._tokens) - 1) + 1):
                rest = self._tokenizer.decode(self._tokens[count:])
                if not rest or rest.startswith("\ufffd") or not text.endswith(rest):
                    continue
                removed = len(text) - len(rest)
                if removed > self._emitted:
                    continue
                del self._tokens[:count]
                self._emitted -= removed
                text = rest
                break
            else:
                break

    def finish(self) -> str:
        """Flush any held suffix once; an incomplete character remains U+FFFD."""
        if self.stopped or self._finished:
            return ""
        self._finished = True
        remainder = self._tokenizer.decode(self._tokens)[self._emitted :]
        matches = [remainder.find(stop) for stop in self._stops]
        matches = [position for position in matches if position >= 0]
        if matches:
            self.stopped = True
            return remainder[: min(matches)]
        return remainder
