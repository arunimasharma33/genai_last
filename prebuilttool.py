from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

search_tool=TavilySearchResults(max_results=5)
llm=ChatMistralAI(model="mistral-small-2506", temperature=0.7)

prompt=ChatPromptTemplate.from_template(
    "You are a helpful assistant that summarizes the following search results into a clear bullet points. {news}"
)

parser=StrOutputParser()
chain= prompt|llm|parser

news_result=search_tool.run("What are the latest news about AI?")

summary=chain.invoke(news_result)

print(summary)