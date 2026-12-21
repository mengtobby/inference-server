from forkserve.model.tokenizer import format_chat

SINGLE = "Hello"
SHORT = "The capital of France is"
CHAT_MESSAGES = [
    ("system", "You are a helpful assistant."),
    ("user", "Explain what a KV cache is in one sentence."),
]
CHAT = format_chat(CHAT_MESSAGES)
LONG = " ".join(
    f"In year {1940 + i}, researchers explored computing, memory, networks, and algorithms."
    for i in range(26)
)
UNICODE = "naïve café — 日本語のテキスト, emoji 🚀🔥, Ωμέγα, ∑∫√ and Ünïcödé"
ALL_PROMPTS = {"single": SINGLE, "short": SHORT, "chat": CHAT, "long": LONG, "unicode": UNICODE}
USER_ONLY_MESSAGES = [("user", "What is 2 + 2?")]
