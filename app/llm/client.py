import openai
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)

from app.config import Settings
from app.llm.errors import (
    LLMAccessError,
    LLMBalanceError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestError,
    LLMTimeoutError,
)
from app.llm.types import LLMMessage, LLMResult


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
        except openai.AuthenticationError as error:
            raise LLMAccessError(
                "LLM provider rejected the API key.",
                request_id=error.request_id,
            ) from error
        except openai.PermissionDeniedError as error:
            raise LLMAccessError(
                "Access to the requested model is denied.",
                request_id=error.request_id,
            ) from error
        except (
            openai.BadRequestError,
            openai.NotFoundError,
            openai.UnprocessableEntityError,
        ) as error:
            raise LLMRequestError(
                "LLM provider rejected the model or request parameters.",
                request_id=error.request_id,
            ) from error
        except openai.RateLimitError as error:
            raise LLMRateLimitError(
                "LLM provider rate limit or quota exceeded.",
                request_id=error.request_id,
            ) from error
        except openai.APITimeoutError as error:
            raise LLMTimeoutError("LLM provider timed out.") from error
        except openai.APIConnectionError as error:
            raise LLMConnectionError(
                "Failed to connect to the LLM provider."
            ) from error
        except openai.APIResponseValidationError as error:
            raise LLMProviderError(
                "LLM provider returned a response in an unexpected format."
            ) from error
        except openai.APIStatusError as error:
            if error.status_code == 402:
                raise LLMBalanceError(
                    "Insufficient balance on the ProxyAPI account.",
                    request_id=error.request_id,
                ) from error
            raise LLMProviderError(
                f"The LLM provider returned HTTP {error.status_code}.",
                request_id=error.request_id,
            ) from error
        except openai.APIError as error:
            raise LLMProviderError(
                "SDK reported an unknown LLM provider error."
            ) from error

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

    def close(self) -> None:
        self._client.close()
