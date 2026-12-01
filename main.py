from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
load_dotenv()

@dataclass
class Context:
    user_id:str

@dataclass
class ResponseFormat:
    summary:str
    temperature_celcius:float
    temperature_fahrenheit:float
    humidity_percentage:float

@tool('locate_user',description='Looks up for user city based on context')
def locate_user(runtime: ToolRuntime[Context]):
    match runtime.context.user_id:
        case 'ABC123':
            return 'New York'
        case 'XYZ456':
            return 'Los Angeles'
        case 'LMN789':
            return 'Chicago'
        case _:
            return 'Unknown Location'

@tool('get_weather',description='Returns the weather info for a city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f'https://wttr.in/{city}?format=j1')
    return response.json()

llm = ChatOpenRouter(model='nvidia/nemotron-3.5-super-vl:free', temperature=0.3)

checkpointer = InMemorySaver()
agent = create_agent(
    model = llm,
    tools = [get_weather, locate_user],
    system_prompt=(
    "You are a weather assistant. For every weather question: "
    "1. Call locate_user first. "
    "2. Pass the returned city to get_weather. "
    "3. Never answer from memory or state that you need to locate the user."
    ),
    context_schema = Context,
    response_format = ResponseFormat,
    checkpointer = checkpointer
)


config = {'configurable': {'thread_id':1}}

response = agent.invoke(
    {
        'messages': [
            {'role': 'user', 'content': 'What is the current weather like ?'}
        ]
    },
    config=config,
    context=Context(user_id='ABC123'))
#print (response)
print(response['structured_response'])