import asyncio
import nest_asyncio
from datasets import load_dataset
from pathlib import Path
from llama_index.core.evaluation import FaithfulnessEvaluator, CorrectnessEvaluator, RelevancyEvaluator
import os
from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex

hf_token = os.environ["HUGGING_FACE_TOKEN"]

nest_asyncio.apply()
db = chromadb.PersistentClient(path = "/home/itz-amethyst/dev/hugging_face_course/Unit2/LlamaIndex/init_alfred_chroma_db")
chroma_collection = db.get_or_create_collection("alfred")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

llm = HuggingFaceInferenceAPI(
    model_name="Qwen/Qwen2.5-Coder-32B-Instruct",
    temperature=0.7,
    max_tokens=100,
    token=hf_token,
)

llm_to_respond = HuggingFaceInferenceAPI(
    model_name="Qwen/Qwen2.5-Coder-32B-Instruct",
    token=hf_token,
)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store, embed_model=embed_model
)


dataset = load_dataset(path="dvilasuero/finepersonas-v0.1-tiny", split="train")
data_path = "/home/itz-amethyst/dev/hugging_face_course/Unit2/LlamaIndex/data"

Path(data_path).mkdir(parents=True, exist_ok=True)
for i, persona in enumerate(dataset):
    with open(Path(data_path) / f"persona_{i}.txt", "w") as f:
        f.write(persona["persona"])

# reader = SimpleDirectoryReader(input_dir="./")
reader = SimpleDirectoryReader(input_dir=data_path)
documents = reader.load_data()
len(documents)
# llm.complete("Hi, how are you")

pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_overlap=0),
        embed_model,
    ],
    vector_store = vector_store
)

# nodes = await pipeline.arun(documentls = Document.emaple())
# Async version
# async def init_nodes():
#
#     nodes = await pipeline.arun(documents = documents[:10])
#     return len(nodes)
# asyncio.run(init_nodes())

nodes = pipeline.run(documents = documents[:10])
len(nodes)

query_engine = index.as_query_engine(
    llm=llm_to_respond,
    response_mode="tree_summarize",
)
# as_retriever: For basic document retrieval, returning a list of NodeWithScore objects with similarity scores
# as_query_engine: For single question-answer interactions, returning a written response
# as_chat_engine: For conversational interactions that maintain memory across multiple messages, returning a written response using chat history and indexed context
response = query_engine.query(
    "Respond using a persona that describes author and travel experiences?"
)
print(response)

# query index
evaluator = FaithfulnessEvaluator(llm=llm)
correctness_evaluator = CorrectnessEvaluator(llm=llm)
relevancy_evaluator = RelevancyEvaluator(llm=llm)
eval_result = evaluator.evaluate_response(response=response)

# Even can trace the answer with llama_trace
print(eval_result.passing)
