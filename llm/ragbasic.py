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

knowledge_base={
    "age": "age is 25",
    "test": "this is bad test",

}

def retrive_info(question: str):
    question_lower=question.lower()
    if "age" in question_lower:
        return knowledge_base["age"]
    elif "test" in question_lower:
        return knowledge_base["test"]
    else:
        return None



def ask_llm(question: str):
    context=retrive_info(question)
    system_prompt = f"""give answer in one line in 10 word only and based on conext where conext is {context}"""
    message1={
        "role": "system",
        "content": system_prompt
        }
    message={
        "role": "user",
        "content": question
    }
    messages=[message1, message]
    response=client.chat.completions.create(model=model, messages=messages)
    answer=response.choices[0].message.content
    return answer

print(ask_llm("tell teh agess"))