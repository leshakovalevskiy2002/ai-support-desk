from uuid import uuid4

from app.chat_service import (
    ChatReply,
    ChatService,
    ChatServiceError,
    ChatStreamCompleted,
    ChatTextDelta,
)


def print_usage(result: ChatReply) -> None:
    if result.total_tokens is None:
        print("LLM provider did not return token usage statistics.")
        return

    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")
    print(f"Total tokens: {result.total_tokens}")


def print_metadata(result: ChatReply) -> None:
    print(f"Response session ID: {result.session_id}")
    print(f"Total messages: {result.history_messages}")
    print(f"Count of history messages: {result.context_history_messages}")
    print(f"Count of removed history messages: {result.removed_history_messages}")
    print(f"Approximate amount of input tokens: {result.estimated_prompt_tokens}")
    print(f"Summary saved: {'yes' if result.has_summary else 'no'}")
    print(f"Summary updated this turn: {'yes' if result.summary_updated else 'no'}")
    print(f"Prompt: {result.prompt_id}@{result.prompt_version}")
    print(f"Response time: {result.elapsed_seconds:.2f} s")
    print_usage(result)
    print(f"Response ID: {result.response_id}")


def run_console(service: ChatService, app_env: str, configured_model: str) -> None:
    print(f"Environment: {app_env}")
    print(f"Configured model: {configured_model}")

    session_id = uuid4().hex
    print(f"Session ID: {session_id}")
    print("Commands: /new - new chat, /exit - exit chat.")
    print("To interrupt streaming enter Ctrl+C")

    while True:
        user_text = input("Enter your message: ")
        command = user_text.strip()

        if command == "/exit":
            return

        if command == "/new":
            service.reset_session(session_id)
            session_id = uuid4().hex
            print(f"New session ID: {session_id}")
            continue

        stream = service.stream_reply(session_id, user_text)
        result: ChatReply | None = None
        received_text = False

        print("Assistant: ", end="", flush=True)

        try:
            for event in stream:
                if isinstance(event, ChatTextDelta):
                    received_text = True
                    print(event.text, end="", flush=True)
                elif isinstance(event, ChatStreamCompleted):
                    result = event.result
        except KeyboardInterrupt:
            stream.close()
            print("\nStreaming interrupted. The answer didn't save to the history.")
            continue
        except ChatServiceError as error:
            stream.close()
            print()
            if received_text:
                print(f"The stream was interrupted: {error}")
            else:
                print(f"The chat error: {error}")
            continue

        print()

        if result is None:
            print("Chat error: the stream ended without a result.")
            continue

        print_metadata(result)
