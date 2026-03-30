"""Entry point — run with: python main.py"""

import uvicorn
from app.config import config

if __name__ == "__main__":
    uvicorn.run(
        "app.api:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.reload,
        log_level=config.server.log_level,
    )
