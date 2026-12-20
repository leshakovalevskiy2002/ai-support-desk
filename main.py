from pydantic import ValidationError

from app.chat_history import SlidingWindowHistory, TokenCounter
from app.chat_service import ChatService
from app.config import Settings
from app.console import run_console
from app.llm.client import LLMClient


def main() -> None:
    try:
        settings = Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        print("Configuration errors:")
        for error in exc.errors():
            field_path = ".".join(str(part) for part in error["loc"])
            message = error["msg"]
            print(f"- {field_path}: {message}")
        return

    llm_client = LLMClient(settings)
    token_counter = TokenCounter()
    history_policy = SlidingWindowHistory(
        token_counter=token_counter,
        input_token_budget=settings.chat_input_tokens,
    )
    chat_service = ChatService(
        llm_client=llm_client,
        history_policy=history_policy,
    )

    try:
        run_console(chat_service, settings.app_env, settings.model)
    finally:
        llm_client.close()


if __name__ == "__main__":
    main()
