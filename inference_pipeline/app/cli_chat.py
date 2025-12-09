from .inference import InferencePipeline

def run_cli():
    print("🧠 LLM Chat — type 'exit' to quit\n")
    llm = InferencePipeline()

    while True:
        prompt = input("You: ")
        if prompt.lower() in ["exit", "quit"]:
            break
        answer = llm.generate(prompt)
        print("Model:", answer, "\n")

if __name__ == "__main__":
    run_cli()
