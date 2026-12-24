"""Bounded request bodies for the supported API subset."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Token = Annotated[int, Field(ge=0, le=2147483647, strict=True)]
Prompt = (
    Annotated[str, Field(max_length=1000000)] | Annotated[list[Token], Field(max_length=131072)]
)
Stop = Annotated[str, Field(min_length=1, max_length=128)]


class Body(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class Sampling(Body):
    max_tokens: int = Field(default=256, ge=1, le=131072)
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0, le=2147483647)
    seed: int | None = Field(default=None, ge=0, le=9223372036854775807)
    stop: Stop | Annotated[list[Stop], Field(max_length=4)] | None = None
    stream: bool = False


class Completion(Sampling):
    model: str = Field(default="forkserve", max_length=256)
    prompt: Prompt
    n: int = Field(default=1, ge=1, le=64)


class Message(Body):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=1000000)


class Chat(Sampling):
    model: str = Field(default="forkserve", max_length=256)
    messages: list[Message] = Field(min_length=1, max_length=1024)
    n: int = Field(default=1, ge=1, le=64)


class Turn(Sampling):
    """Sampling for one session turn: greedy unless asked otherwise."""

    temperature: float = Field(default=0.0, ge=0, le=2)
    ignore_eos: Literal[False] = False


class FirstTurn(Turn):
    """A turn started with the session. Unknown fields are refused, so a stray `append` or
    `n` is not silently dropped."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SessionCreate(Body):
    prompt: Prompt
    ttl_seconds: float = Field(default=600, gt=0, le=31536000)
    generate: FirstTurn | None = None


class SessionGenerate(Turn):
    append: Prompt = ""


class Fork(Body):
    at_token: int | None = Field(default=None, ge=1, le=131072)
    n: int = Field(default=1, ge=1, le=64)


class Truncate(Body):
    to_token: int = Field(ge=1, le=131072)
