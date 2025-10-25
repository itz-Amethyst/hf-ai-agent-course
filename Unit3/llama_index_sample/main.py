from hugging_face_course.Unit3.llama_index_sample.tools import search_tool
from hugging_face_course.Unit3.llama_index_sample.hub_stat import hub_model_tool
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from llama_index.core.workflow import Context
import os
import asyncio

hf_token = os.environ["HUGGING_FACE_TOKEN"]

llm = HuggingFaceInferenceAPI(
    model_name="Qwen/Qwen2.5-Coder-32B-Instruct", huggingfacehub_api_token=hf_token
)

workflow = AgentWorkflow.from_tools_or_functions([search_tool, hub_model_tool], llm=llm)

ctx = Context(workflow)

async def main():
    response = await workflow.run(
        "What's the second mmost poopular city in japan ?", ctx=ctx
    )
    print("Response : ", response)
    response2 = await workflow.run(
        "One of our guests is from Google. What can you tell me about their most popular model?"
    )
    print("Second Res: ", response2)
    response3 = await workflow.run("What did you answer in the previous command i asked you ?", ctx=ctx)
    print("Result with memory: ", response3)


asyncio.run(main())
