from pydantic import ValidationError

from app.config import Settings
from app.console import run_console
from app.llm.client import LLMClient
from app.support_service import SupportService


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
    support_service = SupportService(llm_client)

    try:
        run_console(support_service, settings.app_env, settings.model)
    finally:
        llm_client.close()


if __name__ == "__main__":
    main()
