from config import Config
from core.rag_logic import RAGManager
from core.chains import ChainBuilder
from langchain_core.messages import HumanMessage, AIMessage


def main():
    try:
        print("\n" + "=" * 50)
        print("🚀 ENTERPRISE RAG ORCHESTRATOR - CHAT MODE")
        print("=" * 50)

        # 1. Inicializing search engine (Smart Load with Hashing)
        rag_manager = RAGManager("data/knowledge.txt")
        retriever = rag_manager.get_retriever()

        # 2. Build chain (using memory)
        rag_chain = ChainBuilder.create_rag_chain(Config.GROQ_API_KEY, retriever)

        # --- MEMORY STATE ---
        chat_history = []

        print("\n✅ System ready. Make questions about company policies")
        print("👉 Write 'salir' or 'exit' to finish.\n")

        while True:
            question = input("👤 You: ")

            if question.lower() in ['salir', 'exit', 'quit']:
                print("\n👋 ¡Bye!")
                break

            if not question.strip():
                continue

            print("🤖 IA: ", end="", flush=True)

            try:
                response = rag_chain.invoke({
                    "input": question, # user's new question
                    "chat_history": chat_history # chat history
                })

                response_text = response["answer"]
                print(response_text)

                # Update chat history
                chat_history.extend([
                    HumanMessage(content=question),
                    AIMessage(content=response_text)
                ])

                # Clean memory to keep the last 5 records
                if len(chat_history) > 10:
                    chat_history = chat_history[-10:]

            except Exception as e:
                print(f"\n❌ Error with question: {e}")

            print("-" * 30)

    except Exception as e:
        import traceback
        print("\n--- ERROR ---")
        traceback.print_exc()


if __name__ == "__main__":
    main()