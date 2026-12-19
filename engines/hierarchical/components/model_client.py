from __future__ import annotations

from typing import Protocol, TypeVar, overload

from pydantic import BaseModel


Schema = TypeVar("Schema", bound=BaseModel)


class LLM(Protocol):
    async def chat_completion(self, messages, output_schema: type = str, *, max_retries: int | None = None): ...


class OpenAILLM:
    """The structured and text completions needed by the Hierarchical pipeline."""

    def __init__(self, client, model_name: str, max_completion_tokens: int):
        self.client = client
        self.model_name = model_name
        self.max_completion_tokens = max_completion_tokens

    @overload
    async def chat_completion(
        self, messages, output_schema: type[str] = str, *, max_retries: int | None = None,
    ) -> str: ...

    @overload
    async def chat_completion(
        self, messages, output_schema: type[Schema], *, max_retries: int | None = None,
    ) -> Schema: ...

    async def chat_completion(self, messages, output_schema=str, *, max_retries: int | None = None):
        client = self.client if max_retries is None else self.client.with_options(max_retries=max_retries)
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_completion_tokens": self.max_completion_tokens,
        }
        if output_schema is str:
            response = await client.chat.completions.create(**kwargs)
            result = response.choices[0].message.content
        else:
            response = await client.chat.completions.parse(
                **kwargs, response_format=output_schema,
            )
            result = response.choices[0].message.parsed
        if result is None:
            raise ValueError("model returned no completion")
        return result
