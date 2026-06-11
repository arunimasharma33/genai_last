import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# 1. Load Environment Variables
load_dotenv()

# 2. Define Prompt Templates
code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}")
])

explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant who explains code in simple terms"),
    ("human", "Explain the following code in simple words:\n{code}")
])

# 3. Initialize Model and Parser
model = ChatMistralAI(model="mistral-small-2506", temperature=0.7)
parser = StrOutputParser()

# 4. Build Chains
code_chain = code_prompt | model | parser
explain_chain = explain_prompt | model | parser

# 5. RunnableParallel with Passthrough
chain = RunnableParallel({
    "raw_input": RunnablePassthrough(),   # ✅ keeps original input
    "code": code_chain,
    "explanation": explain_chain
})

# 6. Invoke with input
result = chain.invoke({"topic": "binary search", "code": "def binary_search(arr, x): ... "})

# 7. Print Results
print("Raw Input:")
print(result["raw_input"])
print("\nGenerated Code:")
print(result["code"])
print("\nExplanation:")
print(result["explanation"])
