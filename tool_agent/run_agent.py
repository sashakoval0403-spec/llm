from agent.agent_graph import agent_executor

print("Tool-augmented agent ready. Type your message.\n")

history = ""

while True:
    user_input = input("User: ")

    result = agent_executor.invoke({
        "input": user_input,
        "history": history
    })

    answer = result["final_answer"]
    history = result["history"]

    print(f"Assistant: {answer}\n")
