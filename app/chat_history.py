from dataclasses import dataclass

import tiktoken

from app.llm.types import LLMMessage

TOKENS_PER_MESSAGE = 3
REPLY_PRIMER_TOKENS = 3


class ChatHistoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedHistory:
    messages: list[LLMMessage]
    estimated_tokens: int
    context_history_messages: int
    removed_history_messages: int


class TokenCounter:
    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count_text(self, text: str) -> int:
        return len(self._encoding.encode(text))

    def count_messages(
        self, messages: list[LLMMessage], *, include_primer: bool = True
    ) -> int:
        primer_tokens = REPLY_PRIMER_TOKENS if include_primer else 0

        return primer_tokens + sum(
            TOKENS_PER_MESSAGE + self.count_text(message.content)
            for message in messages
        )


class SlidingWindowHistory:
    def __init__(self, token_counter: TokenCounter, input_token_budget: int) -> None:
        if input_token_budget <= 0:
            raise ValueError("The input token budget must be greater than zero.")

        self._token_counter = token_counter
        self._input_token_budget = input_token_budget

    def prepare(
        self,
        developer_message: LLMMessage,
        history: list[LLMMessage],
        user_message: LLMMessage,
        context_messages: list[LLMMessage] | None = None,
    ) -> PreparedHistory:
        turns = self._split_into_turns(history)
        fixed_context = context_messages or []
        required_messages = [developer_message, *fixed_context, user_message]
        required_tokens = self._token_counter.count_messages(required_messages)

        if required_tokens > self._input_token_budget:
            raise ChatHistoryError(
                "The developer instruction, summary and the new message "
                "do not fit within the input budget."
            )

        added_turns: list[list[LLMMessage]] = []
        remaining_tokens_budget = self._input_token_budget - required_tokens

        for turn in reversed(turns):
            tokens = self._token_counter.count_messages(turn, include_primer=False)

            if tokens > remaining_tokens_budget:
                break

            added_turns.append(turn)
            remaining_tokens_budget -= tokens

        selected_history: list[LLMMessage] = []
        for turn in reversed(added_turns):
            selected_history.extend(turn)

        messages = [developer_message, *fixed_context, *selected_history, user_message]
        estimated_tokens = self._token_counter.count_messages(messages)

        return PreparedHistory(
            messages=messages,
            estimated_tokens=estimated_tokens,
            context_history_messages=len(selected_history),
            removed_history_messages=len(history) - len(selected_history),
        )

    @staticmethod
    def _split_into_turns(history: list[LLMMessage]) -> list[list[LLMMessage]]:
        if len(history) % 2 != 0:
            raise ChatHistoryError("The story should consist of complete turns.")

        turns: list[list[LLMMessage]] = []

        for index in range(0, len(history), 2):
            turn = history[index : index + 2]
            roles = [message.role for message in turn]

            if roles != ["user", "assistant"]:
                raise ChatHistoryError("A pair user/assistant messages was expected.")

            turns.append(turn)

        return turns
