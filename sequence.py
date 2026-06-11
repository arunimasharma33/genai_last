import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Load Environment Variables
load_dotenv()



# 2. Define the Prompt Template
# This creates a reusable template where {topic} will be replaced later
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 line"
)

# 3. Initialize the Model
# Use 'mistral-small-latest' or 'mistral-large-latest'
# Ensure you have the correct model name available in your Mistral account
model = ChatMistralAI(
    model="mistral-small-2506",  # ✅ Fixed: Correct model name
    temperature=0.7
)

# 4. Initialize the Output Parser
# Converts the model's response into a plain string
parser = StrOutputParser()

# --- Method A: Step-by-Step Manual Flow (Like your screenshot) ---
chain= prompt | model | parser

result=chain.invoke("quantum physics")
print("Result from Method A:")
print(result)