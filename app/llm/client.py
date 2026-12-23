from collections.abc import Generator
from time import monotonic

import openai
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionStreamOptionsParam,
    ChatCompletionUserMessageParam,
)

from app.config import Settings
from app.llm.errors import (
    LLMAccessError,
    LLMBalanceError,
    LLMClientError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestError,
    LLMTimeoutError,
)
from app.llm.types import (
    LLMMessage,
    LLMResult,
    LLMStreamCompleted,
    LLMStreamEvent,
    LLMTextDelta,
)


def _to_openai_message(message: LLMMessage) -> ChatCompletionMessageParam:
    chat_completions_by_roles = {
        "developer": ChatCompletionDeveloperMessageParam,
        "assistant": ChatCompletionAssistantMessageParam,
        "user": ChatCompletionUserMessageParam,
    }

    cls = chat_completions_by_roles.get(message.role, ChatCompletionUserMessageParam)
    return cls(role=message.role, content=message.content)


class LLMClient:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = OpenAI(
            base_url=str(settings.base_url),
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )

    def generate(self, messages: list[LLMMessage]) -> LLMResult:
        try:
            return self._generate_once(messages)
        except openai.APIError as error:
            raise self._convert_error(error) from error

    def stream(
        self, messages: list[LLMMessage]
    ) -> Generator[LLMStreamEvent, None, None]:
        try:
            yield from self._stream_once(messages)
        except openai.APIError as error:
            raise self._convert_error(error) from error

    @staticmethod
    def _convert_error(error: openai.APIError) -> LLMClientError:
        request_id = getattr(error, "request_id", None)

        if isinstance(error, openai.AuthenticationError):
            return LLMAccessError(
                "LLM provider rejected the API key.",
                request_id=request_id,
            )
        if isinstance(error, openai.PermissionDeniedError):
            return LLMAccessError(
                "Access to the requested model is denied.",
                request_id=request_id,
            )
        if isinstance(
            error,
            (
                openai.BadRequestError,
                openai.NotFoundError,
                openai.UnprocessableEntityError,
            ),
        ):
            return LLMRequestError(
                "LLM provider rejected the model or request parameters.",
                request_id=request_id,
            )
        if isinstance(error, openai.RateLimitError):
            return LLMRateLimitError(
                "LLM provider rate limit or quota exceeded.",
                request_id=request_id,
            )
        if isinstance(error, openai.APITimeoutError):
            return LLMTimeoutError("LLM provider timed out.")
        if isinstance(error, openai.APIConnectionError):
            return LLMConnectionError("Failed to connect to the LLM provider.")
        if isinstance(error, openai.APIResponseValidationError):
            return LLMProviderError(
                "LLM provider returned a response in an unexpected format."
            )
        if isinstance(error, openai.APIStatusError):
            if error.status_code == 402:
                return LLMBalanceError(
                    "Insufficient balance on the ProxyAPI account.",
                    request_id=request_id,
                )
            return LLMProviderError(
                f"LLM provider returned HTTP {error.status_code}.",
                request_id=request_id,
            )
        return LLMProviderError("SDK reported an unknown LLM provider error.")

    def _generate_once(self, messages: list[LLMMessage]) -> LLMResult:
        response = self._client.chat.completions.create(
            messages=[_to_openai_message(message) for message in messages],
            model=self._settings.model,
            temperature=self._settings.temperature,
            max_completion_tokens=self._settings.max_output_tokens,
        )

        if not response.choices:
            raise LLMProviderError("LLM provider returned no completion choices.")

        choice = response.choices[0]
        usage = response.usage

        return LLMResult(
            text=choice.message.content,
            model=response.model,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
            response_id=response.id,
        )

    def _stream_once(
        self, messages: list[LLMMessage]
    ) -> Generator[LLMStreamEvent, None, None]:
        stream = self._client.chat.completions.create(
            messages=[_to_openai_message(message) for message in messages],
            model=self._settings.model,
            temperature=self._settings.temperature,
            max_completion_tokens=self._settings.max_output_tokens,
            stream=True,
            stream_options=ChatCompletionStreamOptionsParam(include_usage=True),
        )

        started_at = monotonic()
        model: str | None = None
        finish_reason: str | None = None
        response_id: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None

        with stream:
            for chunk in stream:
                if monotonic() - started_at > self._settings.stream_timeout_seconds:
                    raise LLMTimeoutError("The stream timed out.")

                model = chunk.model
                response_id = chunk.id

                if chunk.usage:
                    usage = chunk.usage
                    prompt_tokens = usage.prompt_tokens
                    completion_tokens = usage.completion_tokens
                    total_tokens = usage.total_tokens

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason

                text = choice.delta.content
                if text:
                    yield LLMTextDelta(text=text)

        if model is None or response_id is None:
            raise LLMProviderError("The provider ended the stream without metadata.")

        yield LLMStreamCompleted(
            model=model,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            response_id=response_id,
        )

    def close(self) -> None:
        self._client.close()
