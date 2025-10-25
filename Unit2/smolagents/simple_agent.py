from huggingface_hub import login
from smolagents import DuckDuckGoSearchTool, HfApiModel, CodeAgent, tool
from hugging_face_course.Unit2.smolagents.tools import SuperheroPartyThemeTool, catering_service_tool, most_downloaded_model
import hugging_face_course.Unit2.smolagents.analysis
import os
from dotenv import load_dotenv

load_dotenv()

token = os.environ['HUGGING_FACE_TOKEN']
login(token)


# Tool to suggest a menu based on the occasion
@tool
def suggest_menu(occasion: str) -> str:
    """
    Suggests a menu based on the occasion.
    Args:
        occasion (str): The type of occasion for the party. Allowed values are:
                        - "casual": Menu for casual party.
                        - "formal": Menu for formal party.
                        - "superhero": Menu for superhero party.
                        - "custom": Custom menu.
    """
    if occasion == "casual":
        return "Pizza, snacks, and drinks."
    elif occasion == "formal":
        return "3-course dinner with wine and dessert."
    elif occasion == "superhero":
        return "Buffet with high-energy and healthy food."
    else:
        return "Custom menu for the butler."


# Preparing the menu for the party
# Defining authorized imports to give more accessibility to the code agent
agent = CodeAgent(
    tools=[DuckDuckGoSearchTool(), suggest_menu, SuperheroPartyThemeTool(), catering_service_tool, most_downloaded_model],
    model=HfApiModel(),
    additional_authorized_imports=["datetime"],
    max_steps = 10,
    verbosity_level=2
)
# Change to your username and repo name
# agent.push_to_hub('itz-amethyst/testagent')
# agent.run("Search for the best piano music playlist for the bruce wayne mansion")
# agent.run("Prepare a formal menu for the party.")

# Change to your username and repo name
# alfred_agent = agent.from_hub('sergiopaniego/AlfredAgent', trust_remote_code=True)

# alfred_agent.run("Give me the best playlist for a party at Wayne's mansion. The party idea is a 'villain masquerade' theme")

agent.run("Give me the best playlist for a party at the Wayne's mansion. The party idea is a 'villain masquerade' theme")
# RUNS with the help of the most_downloaded_model tools
agent.run(
    "Can you give me the name of the model that has the most downloads in the 'text-to-video' task on the Hugging Face Hub?"
)
