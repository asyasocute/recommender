import uvicorn

from recommender.paths import PORT
from recommender.web.app import app

uvicorn.run(app, host="127.0.0.1", port=PORT)
