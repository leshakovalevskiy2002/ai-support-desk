from app.support_service import SupportService, SupportServiceError, SupportSummary


def print_usage(result: SupportSummary) -> None:
    if result.total_tokens is None:
        print("LLM provider did not return token usage statistics.")
        return

    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")
    print(f"Total tokens: {result.total_tokens}")


def run_console(service: SupportService, app_env: str, configured_model: str) -> None:
    print(f"Environment: {app_env}")
    print(f"Configured model: {configured_model}")

    user_text = input("Input text message: ")

    try:
        support_summary = service.summarize(user_text)
    except SupportServiceError as error:
        print(f"Failed to generate summary: {error}")
        return

    print("\nSummary:")
    print(support_summary.text)

    print("\nResponse metrics:")
    print(f"Prompt: {support_summary.prompt_id}@{support_summary.prompt_version}")
    print(f"Response model: {support_summary.model}")
    print(f"Response time: {support_summary.elapsed_seconds:.2f} s")
    print_usage(support_summary)
    print(f"Response ID: {support_summary.response_id}")
