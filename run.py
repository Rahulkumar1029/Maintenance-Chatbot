from src.pipeline import ask

if __name__ == "__main__":
    while True:
        question = input("You: ")
        if question.lower() in ["exit", "quit"]:
            break
        answer = ask(question)
        print("AI:", answer)
