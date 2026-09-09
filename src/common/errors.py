"""Shared error types for readable, user-facing failures."""
from __future__ import annotations


class DatasetSourceMissingError(RuntimeError):
    """Raised when required raw dataset files are not present on disk.

    Carries enough structure to print an actionable message instead of
    letting a low-level library (e.g. TensorFlow Datasets) surface a raw
    stack trace for what is really just "please download the data".
    """

    def __init__(
        self,
        dataset_name: str,
        missing: list[str],
        expected_dir: str,
        notes: list[str] | None = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.missing = list(missing)
        self.expected_dir = expected_dir
        self.notes = list(notes or [])
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        lines = [
            f"Cannot load dataset '{self.dataset_name}': required source files are missing.",
            "",
            "Missing:",
            *(f"  - {item}" for item in self.missing),
            "",
            "Expected location:",
            f"  {self.expected_dir}",
        ]
        if self.notes:
            lines += ["", "Notes:", *(f"  - {note}" for note in self.notes)]
        return "\n".join(lines)
