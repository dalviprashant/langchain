from langchain_openrouter import ChatOpenRouter
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
load_dotenv()


chatOpenRouterModel = ChatOpenRouter(model='nvidia/nemotron-3.5-super-vl:free', temperature=0.7)

model = init_chat_model(model='nvidia/nemotron-3.5-super-vl:free',model_provider='openrouter', temperature=0.7)

conversation = [
    SystemMessage(content='You are a general weather assistant'),
    HumanMessage(content='What is the current weather like in Pune?'),
    AIMessage(content='The current weather in Pune is sunny with a temperature of 30°C.'),
    HumanMessage(content='Should I carry an umbrella today?')
]
#response = model.invoke(conversation)
for chunk in model.stream(conversation):
    print(chunk.text, end='', flush=True)