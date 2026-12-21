"""Command-line entry point for the multi-agent email assistant."""

from time import perf_counter
from uuid import uuid4

from agents import MODEL, answer
from rag import EMBED_MODEL
from tools import MAILBOX, load_notes

_OLLAMA_ERRORS = {"ConnectError", "ReadTimeout", "WriteTimeout", "ConnectTimeout", "TimeoutException", "HTTPError", "ResponseError"}


def main() -> None:
    thread_id = str(uuid4())
    print(
        f"Yazılım Ekibi E-posta Asistanı | Model: {MODEL} | Embedding: {EMBED_MODEL}\n"
        f"Yüklü: {len(MAILBOX)} e-posta, {len(load_notes())} kalıcı not (memory/*.md) — çıkmak için exit"
    )
    while True:
        try:
            question = input("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nOturum kapatıldı.")
            break
        if not question:
            continue
        if question.casefold() in {"exit", "quit", "çık"}:
            break

        started = perf_counter()
        try:
            reply = answer(question, thread_id)
            print(f"\nAsistan ({perf_counter() - started:.2f}s):\n{reply}")
        except Exception as error:
            if isinstance(error, (OSError, RuntimeError, RecursionError)) or error.__class__.__name__ in _OLLAMA_ERRORS:
                print(f"\nBağlantı/çalışma hatası: {error}. Ollama servisini ve '{MODEL}' modelini kontrol edin.")
            else:
                print(f"\nBeklenmeyen hata: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
