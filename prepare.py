import argparse
import json
import re
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from bs4 import BeautifulSoup
from rag import CORPUS, ROOT, atomic_json, build_index


def extract_article(html):
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article")

    if article is None:
        raise ValueError("На сторінці немає article. Перевірте структуру сайту.")
    for node in article.select("script, style, nav, aside, button, svg"):
        node.decompose()
    for pre in article.find_all("pre"):
        pre.replace_with("\n```\n" + pre.get_text() + "\n```\n")
    for row in article.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
        row.replace_with("\n" + " | ".join(cells) + "\n")

    text = re.sub(r"\n{3,}", "\n\n", article.get_text("\n", strip=True))
    if len(text) < 100:
        raise ValueError("Витягнуто надто мало тексту; сторінку не додано.")
    return text


def download():
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    documents = []
    for source in sources:
        print(f"Завантаження: {source['title']}", flush=True)
        request = Request(source["url"], headers={"User-Agent": "DockerRAG-EducationalPrototype/1.0"})

        with urlopen(request, timeout=45) as response:
            if "text/html" not in response.headers.get("Content-Type", ""):
                raise ValueError(f"Очікувався HTML: {source['url']}")
            html = response.read().decode("utf-8")

        documents.append({**source, "text": extract_article(html),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        })

    for path in sorted((ROOT / "local_notes").glob("*.md")):
        content = path.read_text(encoding="utf-8")
        documents.append({
            "id": path.stem, "title": content.splitlines()[0].lstrip("# "),
            "url": path.relative_to(ROOT).as_posix(), "text": content,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        })

    atomic_json(CORPUS, {"documents": documents})
    print(f"Збережено {len(documents)} документів. Далі: python prepare.py index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "index"])

    args = parser.parse_args()
    try:
        if args.action == "download":
            download()
        else:
            count = build_index()
            print(f"Індекс готовий: {count} фрагментів. Запуск: python -m streamlit run app.py")
    except Exception as exc:
        parser.exit(1, f"Помилка: {exc}\n")
