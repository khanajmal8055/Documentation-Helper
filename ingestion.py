import asyncio
import os
import ssl
import certifi
from typing import Dict, List, Any
from logger import log_info, log_error, log_header, log_success, log_warning
from langchain_postgres import PGVector
from langchain_tavily import TavilyExtract, TavilyCrawl, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# configure SSl context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"]=certifi.where()
os.environ["REQUESTS_CA_BUNDLE"]=certifi.where()


embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2", output_dimensionality=1536)

vector_store = PGVector(embeddings=embeddings, connection=os.environ["CONNECTION"])
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()


async def main():
    """Main async function to orchestrate the entire process"""


if __name__ == "__main__" :
    asyncio.run(main())
