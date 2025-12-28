import asyncio
import os
import json
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.ui import Console
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient


os.environ["OPENAI_API_KEY"] = "Use your own OpenAI API key"

async def main():

    model_client = OpenAIChatCompletionClient(model="gpt-4o")
    agent1 = AssistantAgent(name="Agent1", model_client=model_client)
    agent2 = AssistantAgent(name="Agent2", model_client=model_client)
    await Console(agent1.run_stream(task= "I'm Testing Microsoft AutoGen"))
    state = await agent1.save_state()
    with open("memory.json","w")as f:
        json.dump(state,f, default=str)
    with open("memory.json","r")as f:
        saved_state = json.load(f)
    await agent2.load_state(saved_state)
    await Console(agent2.run_stream(task="What I'm Testing?"))
    await model_client.close()


asyncio.run( main() )
