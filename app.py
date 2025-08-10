from smolagents import CodeAgent, DuckDuckGoSearchTool, HfApiModel, load_tool, tool
import datetime
import requests
import pytz
import yaml
from tools.final_answer import FinalAnswerTool

from Gradio_UI import GradioUI

import os

# You can remove the langchain import since we're not using it
# from langchain_community.tools.nasa.astronomy_picture_of_the_day import NasaApodTool

# Retrieve the API key from the environment variables
nasa_api_key = os.environ.get("APOD_API_KEY")

# Create a variable named NASA_API_KEY that your tool can use
NASA_API_KEY = nasa_api_key

# We can remove this line as well
# nasa_apod_tool = NasaApodTool(nasa_api_key)

@tool
def nasa_apod(date: str = None) -> dict:
    """
    Fetch the Astronomy Picture of the Day (APOD) from NASA.
    Args:
        date (str, optional): Date in YYYY-MM-DD format. Defaults to today.
    Returns:
        dict: Title, date, explanation, image URL.
    """
    base_url = "https://api.nasa.gov/planetary/apod"
    params = {"api_key": NASA_API_KEY}  # This is now correctly defined
    if date:
        params["date"] = date

    response = requests.get(base_url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch APOD. Status: {response.status_code}"}

    return response.json()

# ... (The rest of your code is correct and follows below) ...

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"The current local time in {timezone} is: {local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"


final_answer = FinalAnswerTool()

model = HfApiModel(
    max_tokens=2096,
    temperature=0.5,
    model_id='Qwen/Qwen2.5-Coder-32B-Instruct',
    custom_role_conversions=None,
)

# Import tool from Hub
image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)
duckduckgo_search_tool = DuckDuckGoSearchTool()

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)

agent = CodeAgent(
    model=model,
    tools=[final_answer, nasa_apod, get_current_time_in_timezone, duckduckgo_search_tool, image_generation_tool],
    max_steps=6,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)

GradioUI(agent).launch()

