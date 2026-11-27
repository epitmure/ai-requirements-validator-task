#!/usr/bin/env python3
"""Агент проверки требований.

Что делает:
  1. читает документ с требованиями (PDF, DOCX, MD, TXT);
  2. просит модель Gemini разрезать его на отдельные требования;
  3. проверяет каждое требование по критериям качества;
  4. проверяет весь набор требований целиком;
  5. записывает отчёт на русском языке в файл .md.

Запуск:
  python agent.py docs/requirements.md report.md
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

AGENT_VERSION_FALLBACK = "v1.1"
BATCH_SIZE = 8  # сколько требований проверяем за один запрос к модели

# Критерии качества: ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6) и IEEE 830-1998 (п. 4.3)
CRITERIA_SINGLE = """
Критерии для ОДНОГО требования (ISO/IEC/IEEE 29148, п. 5.2.5):
- Необходимость: требование нужно, не дублирует другое, не лишнее.
- Независимость от реализации: описывает ЧТО нужно, а не КАК сделать (нет навязанных технологий, архитектуры, интерфейса без причины).
- Однозначность: одно прочтение; нет слов вроде «быстро», «удобно», «и т.д.», «при необходимости», «современный», «по возможности».
- Полнота: есть всё нужное для понимания (кто, что, при каких условиях, какой результат, числа и единицы измерения).
- Единичность: одно требование = одна мысль (нет склеенных через «и»/«а также»).
- Осуществимость: выполнимо в разумных рамках по сроку, бюджету, технологиям.
- Проверяемость: можно придумать тест или измерение, которое покажет «выполнено / не выполнено».
- Корректность: формулировка не содержит ошибок и не противоречит предметной области.
"""

CRITERIA_SET = """
Критерии для НАБОРА требований (ISO/IEC/IEEE 29148, п. 5.2.6; IEEE 830, п. 4.3):
- Полнота набора: нет ли очевидных пропусков (например, нет требований по безопасности, ошибкам, ролям, нефункциональным аспектам, интеграциям).
- Согласованность: нет противоречий между требованиями, одинаковые термины для одних и тех же понятий.
- Осуществимость набора: требования вместе выполнимы.
- Ограниченность: ясно, что входит и что НЕ входит в систему.
- Прослеживаемость: требования имеют идентификаторы, понятно, откуда они взялись.
- Различимость приоритетов: видно, что важнее (IEEE 830: ранжирование по важности).
- Отсутствие дублей и лишних проектных решений.
"""

SEVERITY_RU = {"critical": "критично", "major": "существенно", "minor": "незначительно"}


# ---------- чтение документа ----------

def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            pages.append(f"[стр. {number}]\n{page.extract_text() or ''}")
        return "\n\n".join(pages)
    if suffix == ".docx":
        from docx import Document

        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts)
    if suffix in {".md", ".txt", ""}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Формат {suffix} не поддерживается. Используйте PDF, DOCX, MD или TXT.")


# ---------- работа с моделью ----------

def ask_json(client, model: str, prompt: str, retries: int = 5):
    """Отправляет запрос модели и возвращает разобранный JSON.
    При ошибке (лимиты бесплатного тарифа, сбой сети) ждёт и пробует снова."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            return json.loads(response.text)
        except Exception as error:  # noqa: BLE001
            last_error = error
            wait = 20 * attempt
            print(f"  ! Ошибка ({error}). Попытка {attempt}/{retries}, жду {wait} с...")
            time.sleep(wait)
    raise RuntimeError(f"Не удалось получить ответ модели: {last_error}")


def fill(template: str, **values) -> str:
    for key, value in values.items():
        template = template.replace(f"<<{key}>>", value)
    return template


PROMPT_SPLIT = """Ты — опытный бизнес-аналитик. Ниже текст документа с требованиями.
Раздели его на отдельные требования. Требованием считай любое утверждение о том, что система должна делать
или каким свойством обладать. Заголовки, вступления и пояснения требованиями не считай.
Если в одном пункте несколько требований, оставь его одной записью (его склейку отметим позже при проверке).

Для каждого требования верни:
- doc_id: идентификатор из документа (например "FR-1", "3.2.1"); если номера нет — null;
- location: раздел или страница, где оно находится;
- quote: ТОЧНАЯ цитата из документа, без изменений;
- summary: краткая формулировка (до 15 слов).

Ответ строго в JSON: {"requirements": [{"doc_id": ..., "location": ..., "quote": ..., "summary": ...}]}

ДОКУМЕНТ:
<<DOC>>
"""

PROMPT_CHECK = """Ты — строгий рецензент требований. Проверь каждое требование из списка по критериям качества.
Весь документ дан для контекста.
<<CRITERIA>>
Правила:
- Каждое нарушение привязывай к конкретной цитате из требования (поле evidence — точные слова из текста).
- Не придумывай замечаний ради количества. Если требование хорошее — оставь список violations пустым.
- severity: "critical" — по требованию нельзя разрабатывать или тестировать (непроверяемо, противоречиво, неполно);
  "major" — серьёзная неоднозначность или проблема; "minor" — мелкое замечание.
- fix: как переформулировать, одной-двумя фразами, желательно с примером.
- Единичность проверяй ЯВНО: если пункт содержит несколько независимых правил или условий
  (например, несколько предложений с разными правилами), это нарушение «Единичность» — перечисли, какие правила склеены.
- Сверяй требование со ВСЕМ документом: критериями приёмки, примерами, таблицами, диаграммами, описаниями API.
  Если пример или критерий приёмки даёт другой результат, чем формулировка требования, это противоречие (critical).
- Проверяй единицы измерения и типы данных (тенге/тиыны, string/integer и т.п.): они должны быть согласованы.
- Для нефункциональных требований проверяй измеримость: есть ли условия измерения, нагрузка, процентиль, момент начала и конца отсчёта.
- Проверяй граничные случаи и состояния: что происходит при повторе, изменении настройки, отмене, ошибке, пустом значении.
- Пиши на русском.

Ответ строго в JSON:
{"results": [{"id": "R-001", "violations": [{"criterion": "...", "severity": "critical|major|minor",
"evidence": "цитата", "explanation": "почему это нарушение", "fix": "как исправить"}]}]}
Верни запись для КАЖДОГО требования из списка.

ТРЕБОВАНИЯ ДЛЯ ПРОВЕРКИ:
<<BATCH>>

ДОКУМЕНТ ЦЕЛИКОМ:
<<DOC>>
"""

PROMPT_SET = """Ты — строгий рецензент требований. Проверь НАБОР требований целиком и вынеси итог.
<<CRITERIA>>
Правила:
- Ищи противоречия между разными требованиями, пропуски, дубли, лишние проектные решения, неясные границы системы.
- Каждое замечание привязывай к цитатам и идентификаторам требований (related_ids).
- Не пиши общих фраз без привязки к тексту документа.
- Не повторяй замечания, которые уже найдены при проверке отдельных требований (они даны ниже); ищи то, что видно только при сравнении разных частей документа.
- Пересчитай каждый пример и критерий приёмки по правилам из требований: совпадает ли результат? Любое расхождение — противоречие.
- Сравни правила между собой: нет ли пунктов, где одно правило ограничивает поведение, а другое его отменяет или расширяет.
- Сравни описание (список статусов, диаграммы, описание метода) с деталями ниже по тексту: всё ли заявленное описано, и нет ли описанного, но не заявленного.
- Проверь, что единицы измерения и типы данных едины во всём документе.
- Оцени оформление документа как целого: указаны ли версия и дата, заполнены ли чек-лист ревью и блок согласующих, нет ли пустых разделов, прочерков и фраз вроде «заполняется позже».
- Проверь, описано ли всё, что нужно разработке и тестированию: содержимое уведомлений, поведение для неподходящих состояний объекта, чтение и запись данных, коды ошибок, окружения.
- type — одно из: "противоречие", "пропуск", "дубль", "проектное решение", "терминология", "границы системы", "приоритеты", "другое".
- severity: "critical" | "major" | "minor".
- В verdict: ready_for_development (true/false) — можно ли начинать разработку и тестирование;
  reasoning — обоснование в 2-4 предложениях; top_priorities — что исправить в первую очередь (до 7 пунктов, с привязкой к ID).
- Пиши на русском.

Ответ строго в JSON:
{"issues": [{"type": "...", "severity": "...", "related_ids": ["R-001"], "evidence": "цитата",
"explanation": "...", "fix": "..."}],
"verdict": {"ready_for_development": false, "reasoning": "...", "top_priorities": ["..."]}}

СПИСОК ТРЕБОВАНИЙ:
<<LIST>>

УЖЕ НАЙДЕННЫЕ ЗАМЕЧАНИЯ К ОТДЕЛЬНЫМ ТРЕБОВАНИЯМ:
<<FOUND>>

ДОКУМЕНТ ЦЕЛИКОМ:
<<DOC>>
"""


def split_requirements(client, model, text):
    data = ask_json(client, model, fill(PROMPT_SPLIT, DOC=text))
    items = data.get("requirements", []) if isinstance(data, dict) else data
    requirements = []
    for number, item in enumerate(items, start=1):
        requirements.append(
            {
                "id": f"R-{number:03d}",
                "doc_id": item.get("doc_id") or "— (номера нет)",
                "location": item.get("location") or "—",
                "quote": (item.get("quote") or "").strip(),
                "summary": (item.get("summary") or "").strip(),
            }
        )
    return requirements


def check_requirements(client, model, text, requirements):
    results = {}
    for start in range(0, len(requirements), BATCH_SIZE):
        batch = requirements[start : start + BATCH_SIZE]
        print(f"  проверяю требования {batch[0]['id']} … {batch[-1]['id']}")
        payload = [
            {"id": r["id"], "doc_id": r["doc_id"], "location": r["location"], "quote": r["quote"]}
            for r in batch
        ]
        prompt = fill(
            PROMPT_CHECK,
            CRITERIA=CRITERIA_SINGLE,
            BATCH=json.dumps(payload, ensure_ascii=False, indent=1),
            DOC=text,
        )
        data = ask_json(client, model, prompt)
        items = data.get("results", []) if isinstance(data, dict) else data
        for item in items:
            results[item.get("id")] = item.get("violations") or []
    return results


def check_set(client, model, text, requirements, results):
    listing = "\n".join(
        f"{r['id']} (в документе: {r['doc_id']}): {r['quote']}" for r in requirements
    )
    found_lines = []
    for r in requirements:
        for v in results.get(r["id"]) or []:
            found_lines.append(f"{r['id']}: {v.get('criterion', '')} — {v.get('evidence', '')}")
    found = "\n".join(found_lines) or "нет"
    prompt = fill(PROMPT_SET, CRITERIA=CRITERIA_SET, LIST=listing, FOUND=found, DOC=text)
    data = ask_json(client, model, prompt)
    if not isinstance(data, dict):
        data = {}
    return data.get("issues") or [], data.get("verdict") or {}


# ---------- отчёт ----------

def cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def get_version() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
        )
        return commit.decode().strip()
    except Exception:  # noqa: BLE001
        return AGENT_VERSION_FALLBACK


def status_of(violations):
    if violations is None:
        return "❔ не проверено"
    if not violations:
        return "✅ замечаний нет"
    if any(v.get("severity") == "critical" for v in violations):
        return "❌ есть критичные нарушения"
    return "⚠️ есть замечания"


def build_report(doc_path, model, requirements, results, issues, verdict):
    lines = []
    add = lines.append

    add("# Отчёт о проверке требований\n")

    add("## 1. Паспорт прогона\n")
    add("| Поле | Значение |")
    add("|---|---|")
    add(f"| Проверяемый документ | {cell(doc_path.name)} |")
    add(f"| Дата прогона | {date.today().isoformat()} |")
    add(f"| Модель | {cell(model)} |")
    add(f"| Версия агента | {get_version()} |")
    add("")

    add("## 2. Как агент нарезал требования\n")
    add("| ID в отчёте | ID в документе | Краткая формулировка | Цитата |")
    add("|---|---|---|---|")
    for r in requirements:
        add(f"| {r['id']} | {cell(r['doc_id'])} | {cell(r['summary'])} | {cell(r['quote'])} |")
    add("")

    add("## 3. Проверка каждого требования\n")
    for r in requirements:
        violations = results.get(r["id"])
        add(f"### {r['id']} (в документе: {r['doc_id']}) — {status_of(violations)}\n")
        add(f"Расположение: {r['location']}\n")
        quote_lines = (r["quote"] or "—").splitlines() or ["—"]
        add("\n".join(f"> {line}" for line in quote_lines) + "\n")
        for v in violations or []:
            severity = SEVERITY_RU.get(v.get("severity"), v.get("severity", ""))
            add(f"- **{v.get('criterion', 'Критерий не указан')}** ({severity})")
            add(f"  - Где: «{v.get('evidence', '')}»")
            add(f"  - Почему это проблема: {v.get('explanation', '')}")
            add(f"  - Как исправить: {v.get('fix', '')}")
        add("")

    add("## 4. Проверка набора требований\n")
    if not issues:
        add("Замечаний к набору в целом агент не нашёл.\n")
    for number, issue in enumerate(issues, start=1):
        severity = SEVERITY_RU.get(issue.get("severity"), issue.get("severity", ""))
        related = ", ".join(issue.get("related_ids") or []) or "—"
        add(f"### 4.{number}. {issue.get('type', 'Замечание')} ({severity})\n")
        add(f"- Связанные требования: {related}")
        add(f"- Где: «{issue.get('evidence', '')}»")
        add(f"- Почему это проблема: {issue.get('explanation', '')}")
        add(f"- Как исправить: {issue.get('fix', '')}")
        add("")

    total = len(requirements)
    with_violations = sum(1 for r in requirements if results.get(r["id"]))
    total_violations = sum(len(results.get(r["id"]) or []) for r in requirements)
    critical_reqs = [
        r["id"]
        for r in requirements
        if any(v.get("severity") == "critical" for v in (results.get(r["id"]) or []))
    ]
    critical_set = [
        f"4.{n} ({i.get('type', '')}: {', '.join(i.get('related_ids') or [])})"
        for n, i in enumerate(issues, start=1)
        if i.get("severity") == "critical"
    ]

    add("## 5. Сводка\n")
    add(f"- Всего требований: {total}")
    add(f"- Требований с нарушениями: {with_violations}")
    add(f"- Всего нарушений в требованиях: {total_violations}")
    add(f"- Замечаний к набору в целом: {len(issues)}")
    add(f"- Требования с критичными дефектами: {', '.join(critical_reqs) or 'нет'}")
    add(f"- Критичные замечания к набору: {'; '.join(critical_set) or 'нет'}")
    add("")

    add("## 6. Итог\n")
    ready = verdict.get("ready_for_development")
    if ready is True:
        add("**Можно начинать разработку и тестирование.**\n")
    elif ready is False:
        add("**Начинать разработку и тестирование по этому документу пока нельзя.**\n")
    add(f"{verdict.get('reasoning', '')}\n")
    priorities = verdict.get("top_priorities") or []
    if priorities:
        add("Что исправить в первую очередь:\n")
        for number, item in enumerate(priorities, start=1):
            add(f"{number}. {item}")
        add("")

    return "\n".join(lines)


# ---------- запуск ----------

def main():
    parser = argparse.ArgumentParser(description="Агент проверки требований")
    parser.add_argument("input", help="путь к документу с требованиями (PDF, DOCX, MD, TXT)")
    parser.add_argument("output", help="путь к файлу отчёта, например report.md")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or "сюда_вставьте" in api_key:
        sys.exit("Не найден GEMINI_API_KEY. Создайте файл .env по образцу .env.example.")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    doc_path = Path(args.input)
    if not doc_path.exists():
        sys.exit(f"Файл не найден: {doc_path}")

    client = genai.Client(api_key=api_key)

    print(f"1/4 Читаю документ {doc_path.name}...")
    text = read_document(doc_path)
    if not text.strip():
        sys.exit("Из документа не удалось извлечь текст (возможно, это скан без текстового слоя).")

    print("2/4 Режу документ на отдельные требования...")
    requirements = split_requirements(client, model, text)
    if not requirements:
        sys.exit("Модель не нашла в документе ни одного требования.")
    print(f"  найдено требований: {len(requirements)}")

    print("3/4 Проверяю каждое требование...")
    results = check_requirements(client, model, text, requirements)

    print("4/4 Проверяю набор требований целиком...")
    issues, verdict = check_set(client, model, text, requirements, results)

    report = build_report(doc_path, model, requirements, results, issues, verdict)
    Path(args.output).write_text(report, encoding="utf-8")
    print(f"Готово. Отчёт: {args.output}")


if __name__ == "__main__":
    main()
