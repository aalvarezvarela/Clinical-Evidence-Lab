
class Prompt:
	"""Class to handle prompts for the user and the system."""

	def __init__(self, system_message:str, user_message:str):
		self.system_message = system_message.strip()
		self.user_message = user_message.strip()

	def format_user_message(self, **kwargs):
		return self.user_message.format(**kwargs)

	def format_system_message(self, **kwargs):
		return self.system_message.format(**kwargs)

	def create_completion_messages_for_api_call(self, **kwargs) -> list:
		"""Create completion messages for API call. Accepts keyword arguments for message formatting.

		Returns:
			list: List of messages for the API call.
		"""

		messages = [
			{"role": "system", "content": self.format_system_message(**kwargs)},
			{"role": "user", "content": self.format_user_message(**kwargs)},
		]
		return messages

	def __eq__(self, other):
		if not isinstance(other, Prompt):
			# don't attempt to compare against unrelated types
			return NotImplemented

		return (self.sys_msg == other.sys_msg) and (self.usr_msg == other.usr_msg)

	def __str__(self):
		return self.create_completion_messages_for_api_call()