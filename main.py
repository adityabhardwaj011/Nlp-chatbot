from chatbot import Chatbot

def run_chatbot():
    """
    Initializes, trains, and runs the interactive chatbot session.
    """
    # Path to the knowledge base file
    kb_path = 'data/knowledge_base.json'

    # Create and train the chatbot
    bot = Chatbot(knowledge_base_path=kb_path)
    bot.train()

    # Start the interactive session
    print("\nChatbot is ready. Type 'exit' to end the session.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Bot: Goodbye!")
            break
        
        response = bot.get_response(user_input)
        print(f"Bot: {response}")

if __name__ == "__main__":
    run_chatbot()