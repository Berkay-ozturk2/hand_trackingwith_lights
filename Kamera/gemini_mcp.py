import os
from mcp.server.fastmcp import FastMCP
from google import genai
from google.genai import types

mcp = FastMCP("gemini-research")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

@mcp.tool()
def research_with_gemini(query: str) -> str:
    """Güncel dokümantasyon, API değişiklikleri, sürücü sorunları ve teknik araştırma için Google Arama destekli Gemini'ye sorar."""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=query,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    )
    return response.text or "Sonuç alınamadı."

if __name__ == "__main__":
    mcp.run()