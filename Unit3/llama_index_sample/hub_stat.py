from llama_index.core.tools import FunctionTool
from huggingface_hub import list_models

def get_hub_models(author: str) -> str:
    try:
        model = list(list_models(author=author, sort="downloads", direction= -1, limit=1))

        if model:
            model = model[0]
            return f"Here is the most downloaded model by {author}, which is {model.id} with {model.downloads} downloads."

        else:
            return f"No model found for {author}"
    except Exception as e:
            return f"Error fetching model for {author} : {str(e)}"

hub_model_tool = FunctionTool.from_defaults(get_hub_models)

print(hub_model_tool("google"))
