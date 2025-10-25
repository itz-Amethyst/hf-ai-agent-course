from hugging_face_course.Unit3.simple_rag.tools import docs
from langchain_community.retrievers import BM25Retriever
from langchain.tools import Tool

bm25_retriever = BM25Retriever.from_documents(docs)


def extract_text(query:str) -> str:
    results = bm25_retriever.get_relevant_documents(query)
    if results:
        return "\n\n".join([doc.page_content for doc in results[:3]])
    else:
        return "No matching guest information found."

guest_inforation_tool = Tool(
    name="Guest Information",
    func=extract_text,
    description="Useful for when you need to answer questions about guest information.",
)
