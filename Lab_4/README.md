# ЛР4. Імітаційне навчання контролера рою — варіант 17

Усе для лабораторної — у цій теці (`student/variant_17/`), команди нижче — з неї:

- `data/` — дані варіанта: записи симулятора, сценарії, `variant.json` (опис полів — у `data/README.md`);
- `simulator/` — симулятор swarm-sim (з 3D-пультом);
- `models/reynolds.onnx` — модель Рейнольдса (вчитель);
- `student/` — шаблони коду (`observation.py`, `model.py`, `train.py`);
- `notebooks/ЛР4_старт.ipynb` — стартовий ноутбук.

## Середовище

Python 3.11 і закріплені версії — з `pyproject.toml` / `uv.lock`. Найпростіше — [uv](https://docs.astral.sh/uv/),
з цієї теки:

    uv sync                       # .venv: Python 3.11, torch (CPU), numpy, onnx, onnxruntime, scikit-learn…
    uv run swarm-sim --help       # симулятор як програма (те саме: uv run python -m simulator --help)

Без uv: `python3.11 -m venv .venv`, активуйте його і `pip install -r requirements.txt`; тоді симулятор —
`python -m simulator …` з цієї теки (команда `swarm-sim` з'являється лише після `uv sync` або `pip install -e .`).
У Colab: `!pip install -r requirements.txt`, перезапустіть середовище (Runtime → Restart) і пишіть
`!python -m simulator …`.

## Перші кроки

    uv run swarm-sim check models/reynolds.onnx
    uv run swarm-sim view --model models/reynolds.onnx --variant 17

Далі — стартовий ноутбук і методичні вказівки.
