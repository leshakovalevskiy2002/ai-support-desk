import html
from dataclasses import dataclass
from time import perf_counter

from app.llm.client import LLMClient
from app.llm.errors import LLMClientError
from app.llm.types import LLMMessage
from app.prompts.support_summary import SUPPORT_SUMMARY_PROMPT

DEVELOPER_INSTRUCTION = SUPPORT_SUMMARY_PROMPT.render(response_language="русский")


class SupportServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class SupportSummary:
    text: str
    model: str
    prompt_id: str
    prompt_version: str
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


class SupportService:
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def summarize(self, user_text: str) -> SupportSummary:
        text = user_text.strip()
        if not text:
            raise SupportServiceError("Customer request cannot be empty.")

        safe_text = self._wrap_customer_request(text)

        started_at = perf_counter()
        try:
            llm_result = self._llm_client.generate(self._build_messages(safe_text))
        except LLMClientError as error:
            raise SupportServiceError(
                f"Failed to get model response: {error}"
            ) from error

        elapsed_seconds = perf_counter() - started_at

        if llm_result.finish_reason == "length":
            raise SupportServiceError(
                "Model response was truncated due to length limit."
            )

        if llm_result.finish_reason != "stop":
            raise SupportServiceError(
                "Model didn't return a complete summary. "
                f"Finish reason: {llm_result.finish_reason}."
            )

        summary = self._validate_summary(llm_result.text)

        return SupportSummary(
            text=summary,
            model=llm_result.model,
            prompt_id=SUPPORT_SUMMARY_PROMPT.prompt_id,
            prompt_version=SUPPORT_SUMMARY_PROMPT.version,
            elapsed_seconds=elapsed_seconds,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            response_id=llm_result.response_id,
        )

    @staticmethod
    def _wrap_customer_request(text: str) -> str:
        safe_text = html.escape(text)
        return f"<customer_request>\n{safe_text}\n</customer_request>"

    @staticmethod
    def _build_messages(user_text: str) -> list[LLMMessage]:
        return [
            LLMMessage(role="developer", content=DEVELOPER_INSTRUCTION),
            LLMMessage(role="user", content=user_text),
        ]

    @staticmethod
    def _validate_summary(summary: str | None) -> str:
        if summary is None:
            raise SupportServiceError("Model didn't return summary text.")

        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise SupportServiceError("Model returned an empty summary.")
        return cleaned_summary
