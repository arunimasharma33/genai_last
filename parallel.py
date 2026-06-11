# import os
# from dotenv import load_dotenv
# from langchain_mistralai import ChatMistralAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnableParallel

# # 1. Load Environment Variables
# load_dotenv()

# short_prompt = ChatPromptTemplate.from_template(
#     "Explain {topic} in 1-2 line"
# )
# long_prompt = ChatPromptTemplate.from_template(
#     "Explain {topic} in detail with examples"
# )
# # 2. Define Prompt Templates


# # 3. Initialize the Model
# model = ChatMistralAI(
#     model="mistral-small-2506",  # ✅ Correct model name
#     temperature=0.7
# )


# parser = StrOutputParser()


# chain = RunnableParallel( {
#     "short": short_prompt | model | parser,
#     "long": long_prompt | model | parser
# })
# # 4. Initialize the Output Parser

# result=chain.invoke("quantum physics")
# # 7. Print Results  
# print(result)


import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

# 1. Load Environment Variables
load_dotenv()

# 2. Define Prompt Templates
short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)
long_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail with examples"
)

# 3. Initialize the Model
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.7
)

# 4. Initialize the Output Parser
parser = StrOutputParser()

# 5. Wrap each branch with RunnableLambda to pick its own input
short_chain = RunnableLambda(lambda x: {"topic": x["short_topic"]}) | short_prompt | model | parser
long_chain  = RunnableLambda(lambda x: {"topic": x["long_topic"]})  | long_prompt  | model | parser

# 6. Combine with RunnableParallel
chain = RunnableParallel({
    "short": short_chain,
    "long": long_chain
})

# 7. Provide different topics for each branch
result = chain.invoke({
    "short_topic": "quantum physics",
    "long_topic": "machine learning"
})

# 8. Print Results
print("Short Prompt Result:")
print(result["short"])
print("\nLong Prompt Result:")
print(result["long"])
