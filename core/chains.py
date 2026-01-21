from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain.retrievers import ContextualCompressionRetriever
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


class ChainBuilder:
    @staticmethod
    def create_rag_chain(llm_key: str, retriever):
        llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=llm_key, temperature=0)

        # 1. System Prompt with context
        contextualize_q_system_prompt = (
            "Given a chat history and the user’s latest question, which may refer to context within that history, formulate a standalone question that can be understood without the chat history. Do NOT answer the question—only reformulate it if necessary; otherwise, return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        # This component creates a retriever that understands the history.
        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        # 2. Prompt to ANSWER the question
        system_prompt = (
            "You are an assistant who is an expert in corporate policies."
            "Use the following retrieved context fragments to answer the question."
            "If you do not know the answer, say that you do not know."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        # 3. Create the response chain (combine documents)
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

        # 4. FINAL CHAIN (RAG + Memoria)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        return rag_chain