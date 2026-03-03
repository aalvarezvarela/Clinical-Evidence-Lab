class Prompt:
    """Template wrapper for system/user chat prompts."""

    def __init__(self, system_message: str, user_message: str):
        self.system_message = system_message.strip()
        self.user_message = user_message.strip()

    def format_user_message(self, **kwargs):
        return self.user_message.format(**kwargs)

    def format_system_message(self, **kwargs):
        return self.system_message.format(**kwargs)

    def create_completion_messages_for_api_call(self, **kwargs) -> list:
        return [
            {"role": "system", "content": self.format_system_message(**kwargs)},
            {"role": "user", "content": self.format_user_message(**kwargs)},
        ]

