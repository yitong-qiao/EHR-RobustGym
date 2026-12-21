from typing import Literal


class Chat:
    def __init__(self):
        self.messages = []

    def close(self):
        self.messages = []

    def add_message(
        self, role: Literal["user", "assistant", "info"], content: str
    ):
        if role not in ("user", "assistant", "info"):
            raise ValueError("Role must be 'user', 'assistant', or 'info'")
        self.messages.append({"role": role, "message": content})
