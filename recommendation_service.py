import logging
import requests
import pandas as pd
from pathlib import Path
import os

from fastapi import FastAPI
from contextlib import asynccontextmanager

logger = logging.getLogger("uvicorn.error")

features_store_url = "http://127.0.0.1:8010"
events_store_url = "http://127.0.0.1:8020"


recommendations_path = Path(os.environ.get(
    "RECOMMENDATIONS_PATH",
    str(Path(__file__).resolve().parent / "final_recommendations_feat.parquet")
))


class Recommendations:
    def __init__(self):
        self.recommendations = {}

    def load(self, path):
        df = pd.read_parquet(path, columns=["user_id", "item_id", "rank"])
        df = df.sort_values(["user_id", "rank"])
        self.recommendations = (
            df.groupby("user_id")["item_id"].apply(list).to_dict()
        )
        logger.info("Loaded recommendations for %s users", len(self.recommendations))

    def get(self, user_id: int, k: int = 100):
        return [int(item_id) for item_id in self.recommendations.get(user_id, [])[:k]]


rec_store = Recommendations()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting")
    rec_store.load(recommendations_path)
    yield
    logger.info("Stopping")


app = FastAPI(
    title="recommendations",
    lifespan=lifespan
)


def dedup_ids(ids):
    """
    Дедублицирует список идентификаторов,
    оставляя только первое вхождение
    """

    return list(dict.fromkeys(ids))


@app.post("/recommendations_offline")
async def recommendations_offline(user_id: int, k: int = 100):
    """
    Возвращает список офлайн-рекомендаций длиной k
    для пользователя user_id
    """

    recs = rec_store.get(user_id, k)

    return {"recs": recs}


@app.post("/recommendations_online")
async def recommendations_online(user_id: int, k: int = 100):
    """
    Возвращает список онлайн-рекомендаций длиной k
    для пользователя user_id
    """

    headers = {
        "Content-type": "application/json",
        "Accept": "application/json"
    }

    # Получаем три последних события пользователя
    params = {"user_id": user_id, "k": 3}

    resp = requests.post(
        events_store_url + "/get",
        headers=headers,
        params=params,
        timeout=10
    )

    resp.raise_for_status()
    events = resp.json()["events"]

    # Получаем похожие объекты
    items = []
    scores = []

    for item_id in events:

        params = {"item_id": item_id, "k": k}

        resp = requests.post(
            features_store_url + "/similar_items",
            headers=headers,
            params=params,
            timeout=10
        )

        resp.raise_for_status()
        item_similar_items = resp.json()

        items += item_similar_items["item_id_2"]
        scores += item_similar_items["score"]

    # Сортируем объекты по убыванию score
    combined = list(zip(items, scores))
    combined = sorted(
        combined,
        key=lambda x: x[1],
        reverse=True
    )

    combined = [item for item, _ in combined]

    # Удаляем дубликаты
    recs = dedup_ids(combined)

    # Возвращаем первые k рекомендаций
    return {"recs": recs[:k]}


@app.post("/recommendations")
async def recommendations(user_id: int, k: int = 100):
    """
    Возвращает список смешанных рекомендаций длиной k
    для пользователя user_id
    """

    # Получаем офлайн- и онлайн-рекомендации
    recs_offline = await recommendations_offline(user_id, k)
    recs_online = await recommendations_online(user_id, k)

    recs_offline = recs_offline["recs"]
    recs_online = recs_online["recs"]

    recs_blended = []

    min_length = min(len(recs_offline), len(recs_online))

    # Онлайн-рекомендации занимают нечётные места,
    # офлайн-рекомендации — чётные
    for i in range(min_length):
        recs_blended.append(recs_online[i])
        recs_blended.append(recs_offline[i])

    # Добавляем оставшиеся элементы
    recs_blended += recs_online[min_length:]
    recs_blended += recs_offline[min_length:]

    # Удаляем дубликаты
    recs_blended = dedup_ids(recs_blended)

    # Оставляем только первые k рекомендаций
    recs_blended = recs_blended[:k]

    return {"recs": recs_blended}

    