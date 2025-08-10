from smolagents import CodeAgent, DuckDuckGoSearchTool, HfApiModel, load_tool, tool
import datetime
import requests
import pytz
import yaml
from tools.final_answer import FinalAnswerTool
from Gradio_UI import GradioUI

NASA_API_KEY = "R08fTFtOvVV8lQcazvHGYWZ3AMuPUQfQ9FXY4C8g"  

@tool
def nasa_apod(date: str = None) -> dict:
    """
    Fetch the Astronomy Picture of the Day (APOD) from NASA.
    """
    base_url = "https://api.nasa.gov/planetary/apod"
    params = {"api_key": NASA_API_KEY}
    if date:
        params["date"] = date
    response = requests.get(base_url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch APOD. Status: {response.status_code}"}
    return response.json()

@tool
def nasa_mars_rover_photos(rover: str = "curiosity", sol: int = 1000) -> dict:
    """
    Fetch latest photos from a NASA Mars rover.
    Args:
        rover (str): Name of the rover ('curiosity', 'opportunity', 'perseverance').
        sol (int): Martian sol (day) to get photos from.
    """
    url = f"https://api.nasa.gov/mars-photos/api/v1/rovers/{rover}/photos"
    params = {"sol": sol, "api_key": NASA_API_KEY}
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch Mars Rover photos. Status: {response.status_code}"}
    return response.json()

@tool
def nasa_neo_ws(start_date: str = None, end_date: str = None) -> dict:
    """
    Fetch near-Earth object (asteroid) data from NASA NeoWs.
    Args:
        start_date (str): YYYY-MM-DD format.
        end_date (str): YYYY-MM-DD format.
    """
    url = "https://api.nasa.gov/neo/rest/v1/feed"
    params = {"api_key": NASA_API_KEY}
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch asteroid data. Status: {response.status_code}"}
    return response.json()

@tool
def nasa_epic_images() -> dict:
    """
    Fetch latest Earth images from NASA EPIC (DSCOVR).
    """
    url = "https://api.nasa.gov/EPIC/api/natural/images"
    params = {"api_key": NASA_API_KEY}
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return {"error": f"Failed to fetch EPIC images. Status: {response.status_code}"}
    return response.json()

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """
    Fetch the current local time in a specified timezone.
    """
    try:
        tz = pytz.timezone(timezone)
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

image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)
duckduckgo_search_tool = DuckDuckGoSearchTool()

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)

agent = CodeAgent(
    model=model,
    tools=[
        final_answer,
        nasa_apod,
        nasa_mars_rover_photos,
        nasa_neo_ws,
        nasa_epic_images,
        get_current_time_in_timezone,
        duckduckgo_search_tool,
        image_generation_tool
    ],
    max_steps=6,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)

GradioUI(agent).launch()
