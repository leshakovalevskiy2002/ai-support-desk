from dataclasses import dataclass
from string import Template


class PromptTemplateError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    version: str
    body: str
    required_variables: frozenset[str]
    optional_variables: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.prompt_id.strip():
            raise PromptTemplateError("Prompt identifier cannot be empty.")
        if not self.version.strip():
            raise PromptTemplateError("Prompt version cannot be empty.")

        duplicated = self.required_variables & self.optional_variables
        if duplicated:
            names = ", ".join(sorted(duplicated))
            raise PromptTemplateError(
                f"Variables cannot be both required and optional: {names}."
            )

        template = Template(self.body)
        if not template.is_valid():
            raise PromptTemplateError(
                "Template text contains an invalid variable placeholder."
            )

        placeholders = frozenset(template.get_identifiers())
        declared = self.required_variables | self.optional_variables

        unknown = placeholders - declared
        if unknown:
            names = ", ".join(sorted(unknown))
            raise PromptTemplateError(
                f"Template text contains undeclared variables: {names}."
            )

        missing = self.required_variables - placeholders
        if missing:
            names = ", ".join(sorted(missing))
            raise PromptTemplateError(
                f"Template text is missing required variables: {names}"
            )

    def render(self, **variables: str) -> str:
        provided = frozenset(variables)
        declared = self.required_variables | self.optional_variables

        missing = self.required_variables - provided
        if missing:
            names = ", ".join(sorted(missing))
            raise PromptTemplateError(f"Missing required variables: {names}.")

        unknown = provided - declared
        if unknown:
            names = ", ".join(sorted(unknown))
            raise PromptTemplateError(f"Unknown variables provided: {names}.")

        invalid = sorted(
            name for name, value in variables.items() if not isinstance(value, str)
        )
        if invalid:
            names = ", ".join(invalid)
            raise PromptTemplateError(f"Variable values must be strings: {names}.")

        context = dict.fromkeys(self.optional_variables, "")
        context.update(variables)

        return Template(self.body).substitute(context).strip()
