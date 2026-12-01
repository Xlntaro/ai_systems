# Пошук у лабораторних ноутбуках

Відкрий термінал у корені репозиторію. Потрібні Python 3.12, доступ до інтернету для першого встановлення та приблизно 135 МБ для ваг і токенізатора. Пошук виконується локально на CPU.

```bash
python3.12 -m venv mkr1/.venv
source mkr1/.venv/bin/activate
python -m pip install -r mkr1/solution/requirements.txt

model_dir="$HOME/.cache/mkr1-e5"
mkdir -p "$model_dir"
model_url="https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726"
curl -fL --retry 2 "$model_url/tokenizer.json" -o "$model_dir/tokenizer.json"
curl -fL --retry 2 "$model_url/onnx/model_int8.onnx" -o "$model_dir/model_int8.onnx"

python mkr1/solution/search.py index
python mkr1/solution/search.py search 'Який український вебкорпус брали для тренування власного GPT?'
```

На NixOS колесам ONNX Runtime може знадобитися `libstdc++.so.6`. Відкрий середовище з Python 3.12 та C++ runtime такою командою, виконай інструкцію вище й перед запуском додай бібліотеки через `export LD_LIBRARY_PATH="$(c++ -print-file-name=libstdc++.so.6 | xargs dirname)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.

```bash
nix shell nixpkgs#python312 nixpkgs#gcc nixpkgs#curl --command bash
```

Команда `search` без аргументів відкриває інтерактивний пошук і повторно використовує завантажену модель для всіх запитів. Додай `--limit 5`, щоб побачити більше варіантів, або `--json` після тексту запиту для повних уривків. Нумерація клітинок починається з 1 і включає клітинки з кодом, хоча пошук індексує лише Markdown. У JSON є також оригінальний ідентифікатор клітинки, якщо він записаний у ноутбуці. Число біля результату — оцінка ранжування, її не слід трактувати як імовірність.

Після редагування ноутбуків повтори команду `index`. Щоб вказати інші шляхи, постав `--root`, `--index` або `--model-dir` перед підкомандою. Якщо модель ще не встановлена або потрібна перевірка за точними словами, запускай BM25 із системним Python без зовнішніх бібліотек.

```bash
python mkr1/solution/search.py search --lexical 'assistant_only_loss'
```

## Відтворення вимірювань

```bash
python mkr1/solution/benchmark.py --mode lexical
python mkr1/solution/benchmark.py --mode semantic
python mkr1/solution/benchmark.py --mode hybrid
```

Кожна команда будує відповідний індекс у пам’яті, а тоді послідовно виконує запити з [queries.json](../evidence/queries.json). У мітках вказані ноутбук і допустимі номери клітинок. Hit@1 та Hit@3 рахуються за джерелом. Час підготовки включає читання ноутбуків і, для AI-режимів, завантаження моделі та індексацію. Медіана пошуку враховує обчислення для запиту та ранжування після підготовки.
