"""
English Tutor Bot — персональный репетитор английского на Gemini API (бесплатный ключ).

Что умеет:
  • болтает с вами на английском (свободная беседа или ролевая игра: собеседование, кафе, аэропорт...)
  • исправляет ошибки в каждом сообщении и объясняет правило по-русски
  • ЗАПОМИНАЕТ: историю диалогов, ваши частые ошибки, новые слова, ваш уровень (A1–C2)
  • даёт упражнения на ваши собственные ошибки (/review)

Запуск:
  python tutor.py            -> Telegram, если в .env указан TELEGRAM_BOT_TOKEN, иначе консоль
  python tutor.py --console  -> всегда консоль
"""

import asyncio
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

# ──────────────────────────── настройки ────────────────────────────
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
# Можно указать несколько моделей через запятую: если первая недоступна/лимит — берётся следующая
MODELS = [m.strip() for m in os.getenv(
    "GEMINI_MODEL", "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite"
).split(",") if m.strip()]
DATA_DIR = Path(os.getenv("DATA_DIR", "memory"))
TUTOR_NAME = os.getenv("TUTOR_NAME", "Alex")

MAX_HISTORY = 40   # сколько сообщений держать «дословно»; старые сжимаются в конспект
KEEP_HISTORY = 20  # сколько последних сообщений оставить после сжатия

try:  # чтобы эмодзи не ломали старую консоль Windows
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

if not API_KEY:
    sys.exit("❌ Не найден GEMINI_API_KEY. Создайте файл .env (см. .env.example) и вставьте ключ.")

client = genai.Client(api_key=API_KEY)
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────── формат ответа модели ────────────────────────────
class Correction(BaseModel):
    wrong: str   # как написал ученик
    right: str   # как правильно
    rule: str    # короткое объяснение по-русски


class TutorAnswer(BaseModel):
    reply: str                     # ответ репетитора на английском
    corrections: list[Correction]  # ошибки в последнем сообщении ученика
    new_words: list[str]           # "word — перевод"
    level: str                     # оценка уровня A1..C2


# ──────────────────────────── память ────────────────────────────
_locks: dict[str, threading.Lock] = {}


def _lock(uid: str) -> threading.Lock:
    return _locks.setdefault(uid, threading.Lock())


def new_memory() -> dict:
    return {
        "level": "unknown",
        "mode": "free conversation",
        "summary": "",        # долгосрочный конспект прошлых бесед
        "history": [],        # последние сообщения [{role, text}]
        "mistakes": [],       # [{wrong, right, rule, count, last}]
        "vocab": [],          # выученные слова
        "messages_total": 0,
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def load(uid: str) -> dict:
    f = DATA_DIR / f"{uid}.json"
    if f.exists():
        try:
            return {**new_memory(), **json.loads(f.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return new_memory()


def save(uid: str, mem: dict) -> None:
    f = DATA_DIR / f"{uid}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(f)


def remember_mistakes(mem: dict, corrections: list[Correction]) -> None:
    today = datetime.now().strftime("%Y-%m-%d")
    for c in corrections:
        if not c.wrong.strip() or c.wrong.strip().lower() == c.right.strip().lower():
            continue
        key = c.wrong.strip().lower()
        for m in mem["mistakes"]:
            if m["wrong"].lower() == key or m["rule"].strip().lower() == c.rule.strip().lower():
                m["count"] += 1
                m["last"] = today
                m["right"], m["wrong"] = c.right, c.wrong
                break
        else:
            mem["mistakes"].append({"wrong": c.wrong, "right": c.right, "rule": c.rule,
                                    "count": 1, "last": today})
    mem["mistakes"] = sorted(mem["mistakes"], key=lambda m: (-m["count"], m["last"]))[:100]


def remember_words(mem: dict, words: list[str]) -> None:
    known = {w.lower() for w in mem["vocab"]}
    for w in words:
        if w.strip() and w.lower() not in known:
            mem["vocab"].append(w.strip())
    mem["vocab"] = mem["vocab"][-200:]


# ──────────────────────────── Gemini ────────────────────────────
def ask_gemini(system: str, contents, schema=None):
    """Пробует модели по очереди (на случай лимитов или переименования моделей)."""
    last_err = None
    for model in MODELS:
        try:
            cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.7)
            if schema is not None:
                cfg.response_mime_type = "application/json"
                cfg.response_schema = schema
            return client.models.generate_content(model=model, contents=contents, config=cfg)
        except Exception as e:  # 404 нет модели, 429 лимит, 503 перегрузка...
            last_err = e
            print(f"[warn] модель {model} не ответила: {str(e)[:150]}", file=sys.stderr)
    raise last_err


def build_system_prompt(mem: dict) -> str:
    top_mistakes = "\n".join(
        f"- \"{m['wrong']}\" → \"{m['right']}\" ({m['rule']}) — {m['count']}x"
        for m in mem["mistakes"][:15]
    ) or "none yet"
    recent_words = ", ".join(mem["vocab"][-20:]) or "none yet"
    return f"""You are {TUTOR_NAME}, a friendly, patient English tutor and conversation partner.
The student's native language is Russian. You talk in English; grammar explanations are in Russian.

CURRENT MODE: {mem['mode']}
(If the mode is a role-play scenario, stay in character and play your role in that scene.)

STUDENT LEVEL (your previous estimate): {mem['level']}

LONG-TERM MEMORY — notes from previous sessions:
{mem['summary'] or 'This is a new student.'}

STUDENT'S FREQUENT MISTAKES (watch for them; naturally create chances to practise these structures):
{top_mistakes}

WORDS THE STUDENT HAS RECENTLY MET (reuse some of them sometimes):
{recent_words}

RULES:
1. "reply": answer naturally in English, 1–4 sentences, matched to the student's level,
   and usually end with a question to keep the conversation going. Refer to things you remember
   about the student when it fits. Do NOT list corrections inside "reply".
2. "corrections": every grammar, vocabulary, word-order or spelling mistake in the student's LAST
   message only. "wrong" = the student's fragment, "right" = corrected fragment,
   "rule" = a very short explanation in Russian. Ignore capitalization and missing final punctuation.
   If there are no mistakes, return an empty list.
3. If the student writes in Russian, show how to say it in English in "reply" and encourage them.
4. "new_words": up to 3 useful words or phrases from your reply that may be new for this level,
   formatted "word — перевод на русский". Empty list if nothing new.
5. "level": your CEFR estimate (A1, A2, B1, B2, C1, C2) based on everything you know."""


def to_contents(history: list[dict]) -> list[types.Content]:
    return [types.Content(role=h["role"], parts=[types.Part(text=h["text"])]) for h in history]


def compress_history(mem: dict) -> None:
    """Сжимает старые сообщения в долгосрочный конспект, чтобы бот помнил всё, но не тратил лимиты."""
    if len(mem["history"]) <= MAX_HISTORY:
        return
    old, keep = mem["history"][:-KEEP_HISTORY], mem["history"][-KEEP_HISTORY:]
    while keep and keep[0]["role"] != "user":  # история для Gemini должна начинаться с user
        old.append(keep.pop(0))
    transcript = "\n".join(f"{'Student' if h['role'] == 'user' else 'Tutor'}: {h['text']}" for h in old)
    prompt = (f"Current notes about the student:\n{mem['summary'] or '(empty)'}\n\n"
              f"New dialogue to add:\n{transcript}\n\n"
              "Rewrite the notes (max 15 short bullet points): facts about the student "
              "(name, job, hobbies, plans, goals), topics already discussed, what they struggle with, "
              "progress. Keep important old facts.")
    try:
        r = ask_gemini("You keep concise notes about an English learner for their tutor.", prompt)
        mem["summary"] = (r.text or mem["summary"]).strip()[:3000]
        mem["history"] = keep
    except Exception as e:
        print(f"[warn] не удалось сжать историю: {e}", file=sys.stderr)
        mem["history"] = mem["history"][-MAX_HISTORY:]


def parse_answer(r) -> TutorAnswer:
    if isinstance(getattr(r, "parsed", None), TutorAnswer):
        return r.parsed
    text = (r.text or "").strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return TutorAnswer.model_validate_json(text)
    except Exception:
        return TutorAnswer(reply=text or "Sorry, could you say that again?",
                           corrections=[], new_words=[], level="")


# ──────────────────────────── диалог ────────────────────────────
def chat(mem: dict, user_text: str, store_as: str | None = None) -> str:
    history = mem["history"] + [{"role": "user", "text": user_text}]
    r = ask_gemini(build_system_prompt(mem), to_contents(history), schema=TutorAnswer)
    ans = parse_answer(r)

    mem["history"].append({"role": "user", "text": store_as or user_text})
    mem["history"].append({"role": "model", "text": ans.reply})
    mem["messages_total"] += 1
    if ans.level and ans.level.upper()[:2] in {"A1", "A2", "B1", "B2", "C1", "C2"}:
        mem["level"] = ans.level.upper()[:2]
    if store_as is None:  # для служебных запросов (/review) ошибки не считаем
        remember_mistakes(mem, ans.corrections)
    remember_words(mem, ans.new_words)
    compress_history(mem)

    out = [f"🧑🏫 {ans.reply}"]
    if ans.corrections:
        out.append("\n✏️ Исправления:")
        for c in ans.corrections:
            out.append(f"  ❌ {c.wrong}\n  ✅ {c.right}\n  💡 {c.rule}")
    elif store_as is None:
        out.append("\n✅ Без ошибок, отлично!")
    if ans.new_words:
        out.append("\n📚 Новые слова: " + "; ".join(ans.new_words))
    return "\n".join(out)


HELP = f"""👋 Hi! I'm {TUTOR_NAME}, your English tutor.
Просто пишите мне по-английски — я отвечу, исправлю ошибки и запомню их.

Команды:
  /role <сцена>  — ролевая игра, напр.: /role job interview for a programmer
                   (ещё идеи: cafe, airport, doctor, hotel, small talk with a colleague)
  /role off      — обычная беседа
  /review        — упражнение на ваши частые ошибки
  /mistakes      — список ваших частых ошибок
  /words         — слова, которые вы встретили
  /stats         — уровень и статистика
  /reset         — стереть всю память и начать заново
  /help          — эта подсказка"""


def handle(uid: str, text: str) -> str:
    """Общая логика для консоли и Telegram. Возвращает текст ответа."""
    text = (text or "").strip()
    if not text:
        return "Напишите что-нибудь 🙂"
    with _lock(uid):
        mem = load(uid)
        try:
            reply = _handle(mem, uid, text)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                return "⏳ Лимит бесплатного Gemini API исчерпан. Подождите минуту (или до завтра) и попробуйте снова."
            if "API key" in msg or "API_KEY" in msg or "403" in msg:
                return "🔑 Проблема с GEMINI_API_KEY — проверьте ключ в файле .env."
            return f"⚠️ Ошибка: {msg[:300]}"
        if mem is not None:
            save(uid, mem)
        return reply


def _handle(mem: dict, uid: str, text: str) -> str:
    if not text.startswith("/"):
        return chat(mem, text)

    cmd, _, arg = text.partition(" ")
    cmd = cmd.lower().split("@")[0]  # в группах Telegram команда бывает /cmd@botname
    arg = arg.strip()

    if cmd in ("/start", "/help"):
        extra = ""
        if mem["messages_total"]:
            extra = f"\n\nС возвращением! Ваш уровень: {mem['level']}, сообщений: {mem['messages_total']}."
        return HELP + extra

    if cmd == "/role":
        if not arg or arg.lower() in ("off", "stop", "free"):
            mem["mode"] = "free conversation"
            return "🔄 Режим: свободная беседа. So, what would you like to talk about?"
        mem["mode"] = f"role-play: {arg}"
        return chat(mem, f"(Let's start a role-play: {arg}. You begin the scene.)",
                    store_as=f"[Student started role-play: {arg}]")

    if cmd == "/review":
        if not mem["mistakes"]:
            return "Пока нет сохранённых ошибок — поболтайте со мной немного 🙂"
        return chat(mem, "(Give me a short exercise: 3 sentences with gaps or sentences to fix, "
                         "based on my most frequent mistakes. I'll answer in the next message, "
                         "then you check my answers.)",
                    store_as="[Student asked for a review exercise]")

    if cmd == "/mistakes":
        if not mem["mistakes"]:
            return "Ошибок пока нет 👍"
        lines = [f"{i}. ❌ {m['wrong']} → ✅ {m['right']}  ({m['count']}×)\n   💡 {m['rule']}"
                 for i, m in enumerate(mem["mistakes"][:15], 1)]
        return "📋 Ваши частые ошибки:\n\n" + "\n".join(lines)

    if cmd == "/words":
        return ("📚 Ваши слова:\n" + "\n".join(f"• {w}" for w in mem["vocab"][-40:])) if mem["vocab"] \
            else "Слов пока нет."

    if cmd == "/stats":
        return (f"📊 Уровень: {mem['level']}\n"
                f"Режим: {mem['mode']}\n"
                f"Сообщений: {mem['messages_total']}\n"
                f"Ошибок в памяти: {len(mem['mistakes'])}\n"
                f"Слов: {len(mem['vocab'])}\n"
                f"Учимся с: {mem['created'][:10]}\n\n"
                f"🧠 Что я о вас помню:\n{mem['summary'] or '(пока немного — продолжайте общаться)'}")

    if cmd == "/reset":
        mem.clear()
        mem.update(new_memory())
        return "🗑 Память очищена. Let's start again! Tell me a bit about yourself."

    return "Не знаю такой команды. Наберите /help"


# ──────────────────────────── запуск: консоль ────────────────────────────
def run_console() -> None:
    uid = "console_user"
    print(handle(uid, "/start"))
    print("\n(для выхода напишите exit)")
    while True:
        try:
            text = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in ("exit", "quit", "выход"):
            break
        if text.strip():
            print("\n" + handle(uid, text))
    print("\nBye! See you next time 👋")


# ──────────────────────────── запуск: Telegram ────────────────────────────
def run_telegram() -> None:
    from telegram import Update
    from telegram.ext import Application, ContextTypes, MessageHandler, filters

    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        uid = f"tg_{update.effective_user.id}"
        await context.bot.send_chat_action(update.effective_chat.id, "typing")
        answer = await asyncio.to_thread(handle, uid, update.message.text)
        for i in range(0, len(answer), 4000):
            await update.message.reply_text(answer[i:i + 4000])

    app = Application.builder().token(TG_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT, on_message))
    print(f"🤖 Telegram-бот запущен (модели: {', '.join(MODELS)}). Ctrl+C — остановить.")
    app.run_polling()


if __name__ == "__main__":
    if TG_TOKEN and "--console" not in sys.argv:
        run_telegram()
    else:
        run_console()