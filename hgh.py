from google import genai
from google.genai.types import HttpOptions

client = genai.Client(
    vertexai=True,
    project="western-mix-500711-k3",
    location="us-central1",
    http_options=HttpOptions(api_version="v1"),
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain transformers."
)

print(response.text)

print(response.usage_metadata)