"""
Загрузка данных Materials Project для обучения генеративной модели распределения свойств.
Нужен API key: https://materialsproject.org/api (профиль → API Keys).
Переменная окружения: MP_API_KEY или передать api_key в load_mp_dataset().
"""
import os
from typing import List, Optional

import numpy as np


# Свойства, которые можно запрашивать у MP (summary)
DEFAULT_PROPERTIES = [
    "formation_energy_per_atom",
    "energy_above_hull",
    "volume",
    "band_gap",
    "density",
]


def load_mp_dataset(
    api_key: Optional[str] = None,
    properties: Optional[List[str]] = None,
    limit: int = 50_000,
    cache_path: Optional[str] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Загружает данные Materials Project и возвращает массив (N, D): N материалов, D свойств.
    Если cache_path задан и файл есть — загружает из кэша (api_key не нужен).
    """
    if properties is None:
        properties = DEFAULT_PROPERTIES
    if cache_path and os.path.isfile(cache_path):
        data = np.load(cache_path)
        return data.astype(np.float32)

    try:
        from mp_api.client import MPRester
    except ImportError:
        raise ImportError("Установите mp-api: pip install mp-api")

    key = api_key or os.environ.get("MP_API_KEY")
    if not key:
        raise ValueError(
            "Materials Project требует API key. "
            "Задайте MP_API_KEY в окружении или api_key=... в load_mp_dataset(). "
            "Ключ: https://materialsproject.org/api"
        )

    with MPRester(key) as mpr:
        docs = mpr.summary.search(
            num_elements=(1, 10),
            fields=properties + ["material_id"],
            limit=limit,
        )
    rows = []
    for d in docs:
        row = []
        skip = False
        for p in properties:
            v = getattr(d, p, None)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                skip = True
                break
            row.append(float(v))
        if not skip and len(row) == len(properties):
            rows.append(row)
    data = np.array(rows, dtype=np.float32)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.save(cache_path, data)
    return data


def get_mp_property_names() -> List[str]:
    return list(DEFAULT_PROPERTIES)
