
import asyncio
import os

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables
load_dotenv()

async def main():

    # Configure OpenAI model
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    # Create HR Assistant Agent
    assistant = AssistantAgent(
        name="hr_assistant",
        model_client=model_client,
        system_message="You are an HR assistant."
    )

    # Send a request to the agent
    response = await assistant.run(
        task="Write a 5-line job description for a Junior Python Developer."
    )

    # Print agent response
    print("\nHR Assistant Response:\n")
    print(response.messages[-1].content)

    # Close model client
    await model_client.close()


# Run asynchronous function
if __name__ == "__main__":
    asyncio.run(main())
