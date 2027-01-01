from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.tools import tool
from typing import Dict, Any
from langchain.agents import create_agent
from langchain.messages import ToolMessage
import os

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = PGVector(embeddings=embedding, connection=os.environ["CONNECTION"])

model = init_chat_model(model="gpt-6-luna", model_provider="openai")


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve relevant documentation to help answer user queries about LangChain."""
    retreived_docs = vector_store.as_retriever().invoke(query, k=4)

    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get("source", "Unknown")}\n\nContent: {doc.page_content}")
        for doc in retreived_docs
    )

    return serialized, retreived_docs


def run_llm(query:str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The user's question
    
    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of Retrieved documents
    """

    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Always cite the sources you use in your answers. "
        "If you cannot find the answer in the retrieved documentation, say so."
    )

    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)

    messages = [{"role": "user", "content": query}]

    response = agent.invoke({"messages": messages})

    answer = response["messages"][-1].text

    context_docs = []

    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)

    return {
        "answer": answer,
        "context": context_docs
    }


if __name__ == "__main__":
    result = run_llm(query="what are deep agent")
    print(result)

