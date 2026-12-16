import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client=Groq(api_key=my_api_key)

model="openai/gpt-oss-120b"
role="user"
prompt="suggest name for my new startup which is a AI based startup which will help people to create their own AI models and deploy them easily"
# message me role and content
message1={
    "role": "system",
    "content": "you are my brand manager and you will help me to create a brand for my new startup"
}

message2={
    "role": role,
    "content": prompt
}

messages=[message1, message2]

response=client.chat.completions.create(model=model, messages=messages,temperature=2,max_tokens=500)
#print(response)

print("#######################################")

answer=response.choices[0].message.content
print(answer)