from llama_index.tools.duckduckgo import DuckDuckGoSearchToolSpec
from llama_index.core.tools import FunctionTool

tool_spec = DuckDuckGoSearchToolSpec()

search_tool = FunctionTool.from_defaults(tool_spec.duckduckgo_full_search)

# response = search_tool("What's  the current price of Bitcoin?")
#
# print("Price is: ",response.raw_output[-1]['body'])

