import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.service import RecService

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state['svc'] = RecService()          # модели готовятся один раз при старте
    yield
    state.clear()


app = FastAPI(title='Music Store RecSys API', version='1.0.0', lifespan=lifespan)


@app.middleware('http')
async def add_timing(request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    response.headers['X-Process-Time-ms'] = f'{(time.perf_counter() - t) * 1000:.1f}'
    return response


class Item(BaseModel):
    item_id: int
    title: str
    score: float


class RecRequest(BaseModel):
    user_id: int = Field(..., ge=1, description='внутренний id пользователя (из interactions.csv)')
    k: int = Field(10, ge=1, le=50)
    model: Literal['popular', 'item_knn', 'content', 'hybrid'] = 'hybrid'


class RecResponse(BaseModel):
    user_id: int
    model: str
    fallback: bool
    version: str
    items: list[Item]


@app.get('/health')
def health():
    return {'status': 'ok', 'version': state['svc'].version}


@app.post('/recommend', response_model=RecResponse)
def recommend(req: RecRequest):
    svc = state['svc']
    items = svc.recommend(req.user_id, req.k, req.model)
    if items is None:                    # холодный старт: новый пользователь получает Popular
        return RecResponse(user_id=req.user_id, model='popular', fallback=True,
                           version=svc.version, items=svc.popular(req.k))
    return RecResponse(user_id=req.user_id, model=req.model, fallback=False,
                       version=svc.version, items=items)


@app.get('/popular', response_model=list[Item])
def popular(k: int = Query(10, ge=1, le=50)):
    return state['svc'].popular(k)


@app.get('/similar/{item_id}', response_model=list[Item])
def similar(item_id: int, k: int = Query(10, ge=1, le=50)):
    items = state['svc'].similar(item_id, k)
    if items is None:
        raise HTTPException(status_code=404, detail='item not found')
    return items