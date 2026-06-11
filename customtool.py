from langchain.tools import tool



@tool   #decorator
def get_greeting(name: str) -> str:
  """Returns a greeting message for the given name."""  #docstring
  return f"Hello, {name}! Welcome to my AI."

result=get_greeting.invoke({"name": "Alice"})
print(result)