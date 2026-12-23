from uuid import uuid4

from app.chat_service import ChatReply, ChatService, ChatServiceError


def print_usage(result: ChatReply) -> None:
    if result.total_tokens is None:
        print("LLM provider did not return token usage statistics.")
        return

    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")
    print(f"Total tokens: {result.total_tokens}")


def run_console(service: ChatService, app_env: str, configured_model: str) -> None:
    print(f"Environment: {app_env}")
    print(f"Configured model: {configured_model}")

    session_id = uuid4().hex
    print(f"Session ID: {session_id}")
    print("Commands: /new - new chat, /exit - exit chat")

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

        try:
            result = service.reply(session_id, user_text)
        except ChatServiceError as error:
            print(f"Failed to reply: {error}")
            continue

        print(f"Assistant: {result.text}")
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
