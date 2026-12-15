"""Persistent user profile and context memory storage."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.config import PROJECT_ROOT

PROFILE_PATH = PROJECT_ROOT / ".user_profile.json"


@dataclass
class UserProfile:
    """User-configured personal context injected into chatbot memory."""

    name: str = ""
    about: str = ""
    memory: str = ""

    @property
    def is_populated(self) -> bool:
        return bool(self.name.strip() or self.about.strip() or self.memory.strip())

    def initials(self) -> str:
        cleaned = " ".join(self.name.strip().split())
        if not cleaned:
            return ""
        parts = cleaned.split(" ")
        if len(parts) == 1:
            return parts[0][0].upper()
        return f"{parts[0][0]}{parts[-1][0]}".upper()

    def to_prompt_block(self) -> str:
        """Render non-empty profile fields for system context memory."""
        lines: list[str] = []
        if self.name.strip():
            lines.append(f"- Name: {self.name.strip()}")
        if self.about.strip():
            lines.append(f"- About: {self.about.strip()}")
        if self.memory.strip():
            lines.append(f"- Memory: {self.memory.strip()}")
        return "\n".join(lines)


def load_user_profile(path: Path = PROFILE_PATH) -> UserProfile:
    """Load saved user profile from disk safely, returning defaults if absent or invalid."""
    if not path.exists():
        return UserProfile()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UserProfile()
        return UserProfile(
            name=str(raw.get("name", "") or "").strip(),
            about=str(raw.get("about", "") or "").strip(),
            memory=str(raw.get("memory", "") or "").strip(),
        )
    except Exception:  # noqa: BLE001
        return UserProfile()


def save_user_profile(profile: UserProfile, path: Path = PROFILE_PATH) -> None:
    """Persist user profile safely to disk."""
    payload = asdict(
        UserProfile(
            name=profile.name.strip(),
            about=profile.about.strip(),
            memory=profile.memory.strip(),
        )
    )
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
