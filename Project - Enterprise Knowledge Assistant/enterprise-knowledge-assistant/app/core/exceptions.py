"""App-wide exception types, each carrying the HTTP status it maps to.

app/main.py registers one handler for KnowledgeAssistantError, so routes and
the layers below them raise domain errors and never build HTTP responses
themselves.
"""


class KnowledgeAssistantError(Exception):
    """Base class for application-specific errors."""

    status_code: int = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidInputError(KnowledgeAssistantError):
    """The question (or another input) failed validation."""

    status_code = 400


class UnsupportedDocumentError(KnowledgeAssistantError):
    """Uploaded file type is not PDF, DOCX or TXT/MD, or could not be parsed."""

    status_code = 415


class DocumentTooLargeError(KnowledgeAssistantError):
    status_code = 413


class DocumentNotFoundError(KnowledgeAssistantError):
    status_code = 404


class ProviderError(KnowledgeAssistantError):
    """An LLM / embedding provider call failed after retries and fallbacks.

    Degrade honestly: name what failed instead of returning a confident
    partial answer.
    """

    status_code = 503
