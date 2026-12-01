"""Знайти пояснення в Markdown-клітинках лабораторних ноутбуків."""

import argparse
import json
from pathlib import Path
import sys
from textwrap import fill, shorten

from corpus import ROOT, LexicalSearch, load_passages


def positive_number(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("значення має бути більшим за нуль")
    return number


def show_hits(hits):
    if not hits:
        print("Збігів за словами немає. Спробуй інший запит.")
    for rank, hit in enumerate(hits, 1):
        print(f"\n{rank}. {hit['path']} — клітинка {hit['cell']} ({hit['score']:.3f})")
        print(fill(shorten(hit["text"], 440, placeholder=" …"), width=93))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="каталог із папками lab1, lab2 тощо")
    parser.add_argument("--index", type=Path, default=ROOT / "mkr1/.index.npz")
    parser.add_argument("--model-dir", type=Path, help="каталог із файлами моделі E5")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="побудувати індекс заново")
    search = commands.add_parser("search", help="знайти клітинки за запитом")
    search.add_argument("query", nargs="?", help="без запиту відкривається інтерактивний режим")
    search.add_argument("--limit", type=positive_number, default=3)
    search.add_argument("--lexical", action="store_true", help="запасний пошук BM25 без моделі")
    search.add_argument("--json", action="store_true", help="повні фрагменти у форматі JSON")
    args = parser.parse_args()
    if args.command == "search" and args.query is not None and not args.query.strip():
        parser.error("запит не може бути порожнім")
    if args.command == "search" and args.json and args.query is None:
        parser.error("--json потребує запиту")

    try:
        if args.command == "search" and args.lexical:
            engine = LexicalSearch(load_passages(args.root))
        else:
            if args.command == "search" and not args.index.is_file():
                raise FileNotFoundError(f"Індекс {args.index} відсутній. Запусти команду index або search --lexical.")
            from semantic import DEFAULT_MODEL_DIR, Embedder, HybridSearch, SemanticSearch

            embedder = Embedder(args.model_dir or DEFAULT_MODEL_DIR)
            if args.command == "index":
                passages = load_passages(args.root)
                SemanticSearch.build(embedder, passages).save(args.index)
                print(f"Збережено {len(passages)} фрагментів у {args.index}")
                return 0
            engine = HybridSearch(SemanticSearch.load(embedder, args.index))

        if args.query is not None:
            hits = engine.search(args.query.strip(), args.limit)
            if args.json:
                print(json.dumps(hits, ensure_ascii=False, indent=2))
            else:
                show_hits(hits)
            return 0

        print("Введи запит українською або англійською. Порожній рядок завершує пошук.")
        while True:
            query = input("\nЗапит> ").strip()
            if not query:
                return 0
            show_hits(engine.search(query, args.limit))
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except (ImportError, OSError, ValueError) as error:
        print(f"Помилка. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
