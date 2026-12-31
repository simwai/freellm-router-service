import os
os.environ["SERVICE_PORT"] = "10110"
from freellm_router_service.app import app
import uvicorn
uvicorn.run(app, host="0.0.0.0", port=10110)