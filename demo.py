import collections
from src.config import MAX_HISTORY_MESSAGES, MODELS as CONFIG_MODELS, load_app_config
from src.llm_service import LLMService

# Load configuration and initialize shared Groq service
_config = load_app_config()
if not _config.groq_api_key:
    raise ValueError("GROQ_API_KEY not found in environment or .env file.")

_service = LLMService(config=_config)
client = _service._client
memory = collections.deque(maxlen=MAX_HISTORY_MESSAGES)

# Active open-source models supported on Groq
MODELS = list(CONFIG_MODELS)


def chat(message):
    memory.append({"role": "user", "content": message})

    response = _service.generate_reply(list(memory), preferred_model=MODELS[0])
    for failed_model, err in response.errors.items():
        print(f"[{failed_model}] Failed: {err}")

    if response.success:
        memory.append({"role": "assistant", "content": response.content})
        return response.content

    # Rollback last message from memory if all APIs fail
    memory.pop()
    return "Error: Unable to connect to fallback models. Please check your network or API key."

if __name__ == "__main__":
    print("Chatbot Ready! Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        cleaned = user_input.strip().strip("'\"").strip().lower()
        if cleaned in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.strip():
            print(f"Chatbot: {chat(user_input)}\n")