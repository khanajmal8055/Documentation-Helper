import asyncio
import os
import re
import ssl
import certifi
from typing import Dict, List, Any
import time 
import requests
from logger import Colors, log_info, log_error, log_header, log_success, log_warning
from langchain_postgres import PGVector
from langchain_tavily import TavilyExtract, TavilyCrawl, TavilyMap
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# configure SSl context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"]=certifi.where()
os.environ["REQUESTS_CA_BUNDLE"]=certifi.where()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10
    )

vector_store = PGVector(embeddings=embeddings, connection=os.environ["CONNECTION"])
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TXT = "https://docs.langchain.com/llms.txt"

def get_documentation_urls() -> List[str]:
    """Find every LangChain Python docs page through the site's llms.txt."""
    llms_text = requests.get(LLMS_TXT, timeout=30).text
    python_line = next(line for line in llms_text.splitlines() if "Build / Python" in line)
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)
    index = requests.get(python_index, timeout=30).text
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)
    return [url for url in urls if "/oss/python" in url]

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]


async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of urls using tavily extract"""
    log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
    response = await tavily_extract.ainvoke(input={"urls":urls})
    results = response.get("results" , [])
    log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")
    return results

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENTS EXTRACTION PHASE")
    tasks = [extract_batch(batch, i+1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []

    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed - {batch_results}") 
            continue

        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                continue

            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]},
                )
            )

        log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")
    return all_docs

# async def index_document_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously"""
    log_info("VECTOR STORAGE PHASE")
    log_info(f"VectorStore indexing: Preparing to add {len(documents)} documents to vector store", Colors.DARKCYAN)

    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(f"VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each")

    async def add_batch(batch: List[Document], batch_num: int):

        try:
            await asyncio.to_thread(vector_store.add_documents, batch)
            log_success(f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} {len(batch)} documents")

        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        
        return True

    tasks = [add_batch(batch, i + 1) for i , batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        ) 
            
async def index_document_async(
    documents: List[Document],
    batch_size: int = 50,
    max_concurrent: int = 2,  # Prevent all batches from firing in the same second
):
    """Process documents in batches asynchronously with rate-limit protection"""
    log_info("VECTOR STORAGE PHASE")
    log_info(
        f"VectorStore indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    semaphore = asyncio.Semaphore(max_concurrent)

    async def add_batch(batch: List[Document], batch_num: int):
        async with semaphore:
            for attempt in range(1, 6):  # Up to 5 attempts if a 429 still occurs
                try:
                    await asyncio.to_thread(vector_store.add_documents, batch)
                    log_success(
                        f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
                    )
                    # Brief pause before releasing semaphore so TPM bucket can replenish
                    await asyncio.sleep(2.5)
                    return True

                except Exception as e:
                    if "429" in str(e) and attempt < 5:
                        wait_time = 3.0 * attempt  # 3s, 6s, 9s, 12s backoff
                        log_warning(
                            f"VectorStore Indexing: Rate limit on batch {batch_num}, retrying in {wait_time}s (attempt {attempt}/5)..."
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        log_error(
                            f"VectorStore Indexing: Failed to add batch {batch_num} - {e}"
                        )
                        return False

    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )


async def main():
    """Main async function to orchestrate the entire process"""
    log_header("DOCUMENT INGESTION PIPELINE")
    log_info(f"llms.txt: Reading Document index from {LLMS_TXT}", Colors.PURPLE)
    urls = get_documentation_urls()
    log_success(f"llms.txt: found {len(urls)} documentation pages")
    
    url_batches = chunk_urls(urls, chunk_size=20)
    all_docs = await async_extract(url_batches)

    ## Split Dcoument into Chunks
    log_header("Document Chunking Phase")
    log_info(f"Text splitter: Processing {len(all_docs)} document with 4000 chunks size and 200 overlap" , Colors.YELLOW)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f"Text Splitter Created: {len(splitted_docs)} chunks from {len(all_docs)} documents")

    await index_document_async(splitted_docs, batch_size=500)
    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")
    vector_store.similarity_search

if __name__ == "__main__" :
    asyncio.run(main())
