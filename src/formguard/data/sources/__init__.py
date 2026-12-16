"""One converter per public dataset. Each exposes ``discover`` (cheap: find files, parse
metadata, report problems) and a conversion function (the actual work)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Report:
    """What a converter found or did, for printing."""

    dataset: str
    found: int = 0
    used: int = 0
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def problem(self, message: str) -> None:
        self.problems.append(message)

    def summary(self, max_problems: int = 10) -> str:
        lines = [f"[{self.dataset}] found {self.found}, used {self.used}"]
        lines += [f"  note: {n}" for n in self.notes]
        for p in self.problems[:max_problems]:
            lines.append(f"  problem: {p}")
        if len(self.problems) > max_problems:
            lines.append(f"  ... and {len(self.problems) - max_problems} more problems")
        return "\n".join(lines)
