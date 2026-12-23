import html
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter

from app.chat_history import ChatHistoryError, SlidingWindowHistory
from app.conversation_summary_service import (
    ConversationSummaryError,
    ConversationSummaryService,
)
from app.llm.client import LLMClient
from app.llm.errors import LLMClientError
from app.llm.types import LLMMessage
from app.prompts.support_chat import SUPPORT_CHAT_PROMPT

CHAT_INSTRUCTION = SUPPORT_CHAT_PROMPT.render()


class ChatServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatReply:
    text: str
    session_id: str
    history_messages: int
    context_history_messages: int
    removed_history_messages: int
    estimated_prompt_tokens: int
    summary_updated: bool
    has_summary: bool
    model: str
    prompt_id: str
    prompt_version: str
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    response_id: str


@dataclass
class ChatSession:
    messages: list[LLMMessage] = field(default_factory=list)
    summary: str | None = None
    lock: Lock = field(default_factory=Lock)


class ChatService:
    def __init__(
        self,
        llm_client: LLMClient,
        history_policy: SlidingWindowHistory,
        summary_service: ConversationSummaryService,
    ) -> None:
        self._llm_client = llm_client
        self._history_policy = history_policy
        self._summary_service = summary_service
        self._sessions: dict[str, ChatSession] = {}
        self._sessions_lock = Lock()

    def reply(self, session_id: str, user_text: str) -> ChatReply:
        session_key = self._normalize_session_id(session_id)

        text = user_text.strip()
        if not text:
            raise ChatServiceError("Message cannot be empty")

        session = self._get_or_create_session(session_key)

        with session.lock:
            user_message = self._build_user_message(text)
            developer_message = self._build_developer_message()
            summary_message = self._build_summary_message(session.summary)
            context_messages = [summary_message] if summary_message is not None else []

            try:
                prepared = self._history_policy.prepare(
                    developer_message=developer_message,
                    history=session.messages,
                    user_message=user_message,
                    context_messages=context_messages,
                )
            except ChatHistoryError as error:
                raise ChatServiceError(
                    f"Failed to prepare the history: {error}"
                ) from error

            started_at = perf_counter()
            summary_updated = False

            if prepared.removed_history_messages > 0:
                try:
                    new_summary = self._summary_service.summarize(
                        previous_summary=session.summary,
                        messages=session.messages,
                    )
                except ConversationSummaryError as error:
                    raise ChatServiceError(f"Failed to summarize: {error}") from error

                summary_updated = True
                summary_message = self._build_summary_message(new_summary)
                if summary_message is None:
                    raise ChatServiceError("Failed to prepare a new summary.")

                try:
                    prepared = self._history_policy.prepare(
                        developer_message=developer_message,
                        history=[],
                        user_message=user_message,
                        context_messages=[summary_message],
                    )
                except ChatHistoryError as error:
                    raise ChatServiceError(
                        f"The new summary doesn't fit within the budget: {error}"
                    ) from error

            try:
                llm_result = self._llm_client.generate(prepared.messages)
            except LLMClientError as error:
                raise ChatServiceError(
                    f"Failed to get model response: {error}"
                ) from error

            elapsed_seconds = perf_counter() - started_at

            if llm_result.finish_reason == "length":
                raise ChatServiceError(
                    "Model response was truncated due to length limit."
                )

            if llm_result.finish_reason != "stop":
                raise ChatServiceError(
                    "Model didn't return a complete response. "
                    f"Finish reason: {llm_result.finish_reason}."
                )

            reply_text = self._validate_reply(llm_result.text)

            assistant_message = LLMMessage(
                role="assistant",
                content=reply_text,
            )

            if summary_updated:
                session.summary = new_summary
                session.messages = [user_message, assistant_message]
            else:
                session.messages.extend([user_message, assistant_message])

            history_messages = len(session.messages)

        return ChatReply(
            text=reply_text,
            session_id=session_key,
            history_messages=history_messages,
            context_history_messages=prepared.context_history_messages,
            removed_history_messages=prepared.removed_history_messages,
            estimated_prompt_tokens=prepared.estimated_tokens,
            summary_updated=summary_updated,
            has_summary=session.summary is not None,
            model=llm_result.model,
            prompt_id=SUPPORT_CHAT_PROMPT.prompt_id,
            prompt_version=SUPPORT_CHAT_PROMPT.version,
            elapsed_seconds=elapsed_seconds,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            total_tokens=llm_result.total_tokens,
            response_id=llm_result.response_id,
        )

    def reset_session(self, session_id: str) -> None:
        session_key = self._normalize_session_id(session_id)

        with self._sessions_lock:
            session = self._sessions.get(session_key)

        if session is None:
            return

        with session.lock:
            session.messages.clear()
            session.summary = None

    @staticmethod
    def _build_user_message(text: str) -> LLMMessage:
        safe_text = html.escape(text)
        return LLMMessage(
            role="user",
            content=f"<customer_message>\n{safe_text}\n</customer_message>",
        )

    @staticmethod
    def _build_developer_message() -> LLMMessage:
        return LLMMessage(role="developer", content=CHAT_INSTRUCTION)

    @staticmethod
    def _validate_reply(reply: str | None) -> str:
        if reply is None:
            raise ChatServiceError("The model did not return any response text.")

        cleaned_reply = reply.strip()
        if not cleaned_reply:
            raise ChatServiceError("The model returned an empty response.")

        return cleaned_reply

    @staticmethod
    def _normalize_session_id(session_id: str) -> str:
        session_key = session_id.strip()
        if not session_key:
            raise ChatServiceError("The session id was not provided.")
        return session_key

    def _get_or_create_session(self, session_key: str):
        with self._sessions_lock:
            session = self._sessions.get(session_key)
            if session is None:
                session = ChatSession()
                self._sessions[session_key] = session
            return session

    @staticmethod
    def _build_summary_message(summary: str | None) -> LLMMessage | None:
        if summary is None:
            return None

        return LLMMessage(
            role="user",
            content=f"<conversation_summary>\n{summary}</conversation_summary>",
        )
