"""
Translation module: Call OpenAI-compatible API for translation, with parallel acceleration
and intelligent content skipping.
"""

import os
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """你是一位专业的学术论文翻译专家。请将以下英文学术论文内容准确翻译为{target_lang}。

翻译要求：
1. 准确传达原文的学术含义，保持专业术语的准确性
2. 译文流畅自然，符合{target_lang}学术写作习惯
3. 数学公式、数学符号、变量名必须原样保留，不要翻译（例如 x ∈ R, L×F, argmin 等保持原文）
4. 引用标记（如 (Author et al., 2024)）保持原文不翻译
5. 专有名词首次出现时可括号标注英文原文
6. 不要添加任何解释或评论，只输出翻译结果
7. 中文字符之间不要加空格，中英文之间也不需要空格
8. 不要输出 Markdown 格式标记
9. 如果文本中包含 <<Fn>> 标记（如 <<F0>>, <<F1>>），这些是公式占位符，必须在译文中原位保留，不要翻译、删除或修改它们"""


class Translator:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        target_lang: str = "中文",
        max_workers: int = 5,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self.target_lang = target_lang or os.getenv("TARGET_LANG", "中文")
        self.max_workers = max_workers

        if not self.api_key:
            raise ValueError(
                "API Key not set. Please set OPENAI_API_KEY in .env file "
                "or pass it as a parameter."
            )

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.system_prompt = SYSTEM_PROMPT.format(target_lang=self.target_lang)

    def translate_text(self, text: str, retries: int = 3) -> str:
        """Translate a single text segment with retry logic."""
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": text},
                    ],
                    temperature=0.3,
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                if attempt < retries - 1:
                    wait_time = 2 ** (attempt + 1)
                    print(f"    Translation error, retrying in {wait_time}s... ({e})")
                    time.sleep(wait_time)
                else:
                    print(f"    Translation failed (retried {retries} times): {e}")
                    return f"[Translation failed: {e}]"

    def translate_blocks(
        self,
        blocks: list,
        skip_types: set[str] | None = None,
    ) -> list:
        """
        Batch-translate content blocks in parallel.
        skip_types: set of block types to skip, e.g. {"table", "figure", "reference", "metadata"}
        """
        if skip_types is None:
            skip_types = {"table", "figure", "reference", "metadata"}

        
        to_translate = []
        for i, block in enumerate(blocks):
            if block.block_type in skip_types:
                continue
            content = block.content.strip()
            if not content or len(content) < 5:
                continue
            
            if content.isdigit():
                continue
            
            if len(content) < 100 and content.startswith('**') and content.endswith('**'):
                if 'Benchmark' in content or 'Generation' in content:
                    continue
            to_translate.append((i, block))

        total = len(to_translate)
        print(f"  {len(blocks)} content blocks total, {total} to translate")

        completed = 0
        lock = asyncio.Lock() if False else None  # placeholder

        def _translate_one(idx_block):
            nonlocal completed
            idx, block = idx_block
            result = self.translate_text(block.content)
            completed += 1
            if completed % 10 == 0 or completed == total:
                print(f"    Progress: {completed}/{total}")
            return idx, result

        
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_translate_one, item): item for item in to_translate}
            for future in as_completed(futures):
                try:
                    idx, translated = future.result()
                    results[idx] = translated
                except Exception as e:
                    idx = futures[future][0]
                    results[idx] = f"[Translation failed: {e}]"

        
        for idx, translated in results.items():
            blocks[idx].translated = translated

        print(f"  Done, translated {len(results)} blocks")
        return blocks
