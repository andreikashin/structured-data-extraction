import asyncio
import csv
import json
import os
import aiohttp
import pandas as pd
from tqdm import tqdm

# ==================== SETUP ====================
INPUT_CSV = "INPUT.csv"     
OUTPUT_CSV = "OUTPUT.csv"  	
TEXT_COLUMN = "description" 

# Стандартный URL для локального сервера LM Studio
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

CONCURRENCY_LIMIT = 4               # Сколько описаний обрабатывать параллельно
CHUNK_SIZE = 500                    # Размер пачки строк для сохранения на диск
# ============================================================

SYSTEM_PROMPT = (
    "You are an automated data extraction robot. Your task is to analyze the product description "
    "provided in Estonian and extract key characteristics. "
    "The response must be STRICTLY in the format of a valid JSON object. "
    "Do NOT write any introductions, polite words, explanations, or Markdown formatting (do NOT use ```json). "
    "Output ONLY the raw, clean JSON.\n\n"
    "Response template:\n"
    "{\n"
    '  "name": "extracted product name",\n'
    '  "product_class": "extracted product category or class",\n'
    '  "supplier": "extracted manufacturer, brand, or supplier"\n'
    "}\n"
    "If a parameter is missing from the text, set its value to null."
)

async def parse_description(session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, text: str) -> dict:
    """Отправляет асинхронный запрос к локальному серверу LM Studio."""
    if pd.isna(text) or not str(text).strip():
        return {"name": None, "product_class": None, "supplier": None}

    # Формируем тело запроса по стандарту OpenAI API
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Текст для анализа:\n{text}"}
        ],
        "temperature": 0.1, # Низкая температура для стабильности извлечения
        # Заставляем LM Studio принудительно возвращать строго JSON структуру
        "response_format": {"type": "json_object"} 
    }

    async with semaphore:
        for attempt in range(3): # 3 попытки на случай сетевого сбоя локалхоста
            try:
                async with session.post(LM_STUDIO_URL, json=payload, timeout=90) as response:
                    if response.status == 200:
                        result = await response.json()
                        # Извлекаем текстовый ответ модели
                        raw_content = result["choices"][0]["message"]["content"]
                        
                        # Парсим строку ответа в Python-словарь
                        data = json.loads(raw_content)
                        return {
                            "name": data.get("name"),
                            "product_class": data.get("product_class"),
                            "supplier": data.get("supplier")
                        }
                    else:
                        # Если сервер вернул ошибку перегрузки, чуть ждем
                        await asyncio.sleep(2)
            except Exception:
                await asyncio.sleep(1 * (attempt + 1))
        
        # Если все попытки упали, пишем ERROR в лог строки
        return {"name": "ERROR", "product_class": "ERROR", "supplier": "ERROR"}

async def process_chunk(session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, chunk_df: pd.DataFrame) -> list:
    """Обрабатывает пачку строк параллельно через семафор."""
    tasks = [
        parse_description(session, semaphore, row[TEXT_COLUMN]) 
        for _, row in chunk_df.iterrows()
    ]
    return await asyncio.gather(*tasks)

async def main():
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    
    print("Подсчет строк в исходном CSV файле...")
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        total_rows = sum(1 for _ in f) - 1 # Минус строка заголовка
    print(f"Найдено строк для обработки: {total_rows}")

    file_exists = os.path.exists(OUTPUT_CSV)

    # Запускаем одну сессию для всех HTTP-запросов
    async with aiohttp.ClientSession() as session:
        # Потоковое чтение гигантского файла пачками (чанками)
        chunk_iterator = pd.read_csv(INPUT_CSV, chunksize=CHUNK_SIZE, encoding="utf-8")
        
        with tqdm(total=total_rows, desc="Парсинг товаров через LM Studio") as pbar:
            for chunk in chunk_iterator:
                # Отправляем пачку в ЛЛМ
                parsed_results = await process_chunk(session, semaphore, chunk)
                
                # Склеиваем исходные данные с новыми колонками ЛЛМ
                results_df = pd.DataFrame(parsed_results)
                output_chunk = pd.concat([chunk.reset_index(drop=True), results_df], axis=1)
                
                # Дописываем результаты в итоговый файл
                output_chunk.to_csv(
                    OUTPUT_CSV, 
                    mode='a', 
                    index=False, 
                    header=not file_exists, 
                    encoding='utf-8'
                )
                file_exists = True # Заголовок пишется только при первом создании файла
                
                pbar.update(len(chunk))

if __name__ == "__main__":
    # Исправление бага Event Loop для Windows сред
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    asyncio.run(main())
