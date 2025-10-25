from smolagents import load_tool, CodeAgent, HfApiModel

image_generation_tool = load_tool(
    "m-ric/text-to-image",
    trust_remote_code=True
)
# Tool from space hugging_face
image_generation_tool_from_space = Tool.from_space(
    "black-forest-labs/FLUX.1-schnell",
    name="image_generator",
    description="Generate an image from a prompt"
)
agent = CodeAgent(
    tools=[image_generation_tool],
    model=HfApiModel()
)

agent2 = CodeAgent(
    tools=[image_generation_tool_from_space],
    model=HfApiModel()
)

agent.run("Generate an luxerious image of ferrai car back in 90s")
# To first improve the command then send it to the tools
agent2.run(
    "Improve this prompt, then generate an image of it.",
    additional_args={'user_prompt': 'A grand superhero-themed party at Wayne Manor, with Alfred overseeing a luxurious gala'}
)
