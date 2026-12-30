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



