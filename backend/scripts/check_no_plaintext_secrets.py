#!/usr/bin/env python
"""CI 密钥闸门：仓库里不允许出现真实形态的 API Key。

背景：2026-12-31 生产事件里，中间件口令是弱口令（jqeval123）且明文躺在仓库与
compose 文件里，攻击者拿到后直接打进了 Celery broker。"密钥写在版本库里"等价于
"密钥公开"，所以这条检查和单元测试一样必须是 CI 门禁，而不是靠人肉自觉。

规则：扫描受版本控制的文本文件，命中"看起来像真密钥"的高熵串即失败。
豁免：文档、测试、示例模板、.env.example 这类本就该写占位符的地方。
用法：python -m scripts.check_no_plaintext_secrets [根目录]
"""
import re
import sys
from pathlib import Path

# 高熵串：常见服务商 Key 前缀 + 足够长度（占位符通常更短或含中文说明）
PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{32,}\b"),          # OpenAI/Anthropic 风格
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                  # AWS Access Key
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),               # GitHub PAT
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),        # Slack
]

# 目录/文件豁免
EXCLUDE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", ".pytest_cache", ".mypy_cache", "reference",
}
EXCLUDE_SUFFIX = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".whl", ".pyc", ".so"}
EXCLUDE_NAME_EXACT = {".env.example", ".env.sample", ".env.template"}
EXCLUDE_NAME_PREFIX = (".env.example", ".env.sample", ".env.template", "env.example")
# 文档与测试里允许出现示例密钥
EXCLUDE_PATH_PARTS = {"docs", "tests", "examples", "example", "sample", "samples", "fixtures"}


def _is_excluded(path: Path, root: Path) -> bool:
    if path.suffix.lower() in EXCLUDE_SUFFIX:
        return True
    if path.name in EXCLUDE_NAME_EXACT or path.name.startswith(EXCLUDE_NAME_PREFIX):
        return True
    try:
        parts = set(path.relative_to(root).parts)
    except ValueError:
        parts = set(path.parts)
    return bool(parts & EXCLUDE_PATH_PARTS)


def scan(root: Path):
    hits = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if _is_excluded(path, root):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PATTERNS:
                m = pat.search(line)
                if m:
                    hits.append((path.relative_to(root), lineno, m.group(0)[:12] + "…"))
                    break
    return hits


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    hits = scan(root)
    if hits:
        print("❌ 检测到疑似明文密钥（已遮蔽，请改用环境变量注入）：")
        for path, lineno, sample in hits:
            print(f"   {path}:{lineno}  {sample}")
        print("\n如确为示例，请把文件移入 docs/ tests/ examples/ 或改名为 *.example")
        return 1
    print("✅ 未发现明文密钥")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
