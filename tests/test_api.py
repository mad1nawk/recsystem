import os
os.environ['RECSYS_DEMO'] = '1'          # демо-датасет: быстро и без скачивания (ставим ДО импорта app)

import pytest
from fastapi.testclient import TestClient
from app.main import app, state


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:            # with запускает lifespan, то есть готовит модели
        yield c


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'


def test_recommend_returns_k_unique_items(client):
    r = client.post('/recommend', json={'user_id': 1, 'k': 5})
    assert r.status_code == 200
    body = r.json()
    ids = [x['item_id'] for x in body['items']]
    assert len(ids) == 5 and len(set(ids)) == 5
    assert body['fallback'] is False


def test_seen_items_are_not_recommended(client):
    svc = state['svc']
    seen = {svc.idx2item[i] for i in svc.hybrid.seen(svc.u2i[1])}
    r = client.post('/recommend', json={'user_id': 1, 'k': 10})
    assert not (seen & {x['item_id'] for x in r.json()['items']})


@pytest.mark.parametrize('model', ['popular', 'item_knn', 'content', 'hybrid'])
def test_all_models_respond(client, model):
    r = client.post('/recommend', json={'user_id': 2, 'k': 3, 'model': model})
    assert r.status_code == 200 and len(r.json()['items']) == 3


def test_unknown_user_gets_popular_fallback(client):
    r = client.post('/recommend', json={'user_id': 999999, 'k': 5})
    assert r.status_code == 200
    assert r.json()['fallback'] is True and r.json()['model'] == 'popular'


@pytest.mark.parametrize('payload', [
    {'user_id': 1, 'k': 0},
    {'user_id': 1, 'k': 1000},
    {'user_id': 0, 'k': 5},
    {'user_id': 1, 'k': 5, 'model': 'magic'},
    {'k': 5},
])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post('/recommend', json=payload).status_code == 422


def test_popular_endpoint(client):
    r = client.get('/popular', params={'k': 4})
    assert r.status_code == 200 and len(r.json()) == 4


def test_similar_ok_and_not_found(client):
    ok = client.get('/similar/1', params={'k': 5})
    assert ok.status_code == 200 and all(x['item_id'] != 1 for x in ok.json())
    assert client.get('/similar/999999').status_code == 404