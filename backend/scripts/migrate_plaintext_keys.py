#!/usr/bin/env python
"""把明文存放的上游 API 密钥迁移为 Fernet 密文。

背景：EncryptedText 是"渐进迁移"设计——历史明文行读时原样返回、写入时才加密。
但库里长期躺着的明文密钥等于把上游凭据裸奔在数据库里；主密钥轮换后，
旧密文也需要用当前主密钥重写一遍。

两种模式：
  --mode plaintext（默认）只处理明文行：把历史明文加密成密文
  --mode rotate               处理全部行：用当前主密钥重加密（含旧主密钥密文）

用法：
  python -m scripts.migrate_plaintext_keys --dry-run      # 只看统计，不写库
  python -m scripts.migrate_plaintext_keys --mode rotate  # 主密钥轮换后重写

脚本只输出条数与标识，绝不打印任何密钥明文。
"""
import argparse
import asyncio
import logging

from sqlalchemy import text

from app.core.crypto import _FERNET_PREFIX, decrypt_value, encrypt_value
from app.core.database import AsyncSessionLocal

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("migrate_plaintext_keys")

# (表名, 密钥列, 名称列)
TARGETS = [
    ("models", "api_key_encrypted", "name"),
    ("model_mappings", "api_key", "name"),
]


def _is_plaintext(value: str) -> bool:
    return bool(value) and not value.startswith(_FERNET_PREFIX)


async def migrate(mode: str, dry_run: bool) -> int:
    changed = 0
    async with AsyncSessionLocal() as session:
        for table, col, name_col in TARGETS:
            sql = text(
                f"SELECT id, {col} AS secret, {name_col} AS label FROM {table} "
                f"WHERE {col} IS NOT NULL AND {col} <> ''"
            )
            rows = (await session.execute(sql)).mappings().all()
            plain = [r for r in rows if _is_plaintext(r["secret"])]
            encrypted = [r for r in rows if not _is_plaintext(r["secret"])]
            logger.info(
                "%s: 共 %d 条（明文 %d / 已密文 %d）",
                table, len(rows), len(plain), len(encrypted),
            )

            targets = plain if mode == "plaintext" else rows
            if not targets:
                continue

            for row in targets:
                stored = row["secret"]
                plaintext = stored if _is_plaintext(stored) else decrypt_value(stored)
                if not plaintext:
                    logger.warning("%s/%s 无法解密，跳过", table, row["label"])
                    continue
                new_secret = encrypt_value(plaintext)
                if dry_run:
                    logger.info("[dry-run] %s/%s 将被重写", table, row["label"])
                    changed += 1
                    continue
                await session.execute(
                    text(f"UPDATE {table} SET {col} = :v WHERE id = :id"),
                    {"v": new_secret, "id": row["id"]},
                )
                changed += 1
            if not dry_run:
                await session.commit()
                logger.info("%s: 已提交", table)
    logger.info("合计处理 %d 条（dry_run=%s）", changed, dry_run)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="迁移明文 API 密钥为 Fernet 密文")
    parser.add_argument("--mode", choices=["plaintext", "rotate"], default="plaintext")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    asyncio.run(migrate(args.mode, args.dry_run))


if __name__ == "__main__":
    main()
