from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI(
    title="API Gateway Microservice",
    version="1.0.0"
)

# Servir les fichiers statiques
app.mount("/static", StaticFiles(directory="static"), name="static")

# Route racine : sert l'interface HTML
@app.get("/", response_class=FileResponse)
async def read_root():
    return FileResponse("static/index.html")

# Endpoint Healthcheck pour orchestrateurs (Docker / Kubernetes)
@app.get("/health")
async def health_check():
    return {"status": "UP", "service": "api-gateway"}