from langchain_core.messages import HumanMessage
from src.graph import build_graph


def main():
    # Create the graph
    app = build_graph()

    # Generate a session ID. In real use, this could be a user ID from Telegram/Web
    #     # If you keep a static ID (e.g., "user_1"), the bot will remember context between restarts
    thread_id = "portfolio_demo_user"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"🤖 NeuroMemory Bot Started (Session: {thread_id})")
    print("Using: Ollama (Llama3) + ChromaDB + LangGraph")
    print("Type 'q' to exit.\n")

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ["q", "quit", "exit"]:
                break

            # Run the graph
            # Note: we pass only the new message.
            # The full history is automatically loaded thanks to the checkpointer (short-term memory)
            inputs = {"messages": [HumanMessage(content=user_input)]}

            # Use stream to display the process
            for event in app.stream(inputs, config=config):
                for key, value in event.items():
                    if key == "generate":
                        # Output the model's response
                        print(f"Bot: {value['messages'][0].content}")

        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()