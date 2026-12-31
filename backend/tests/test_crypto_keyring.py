# 主密钥轮换 / 密钥环回归测试
#
# 背景：上游 API 密钥以 Fernet 密文落库，但主密钥一旦更换，旧密文就再也解不开——
# 一次轮换 = 人工重录全部模型密钥。密钥环（当前主密钥 + 历史主密钥列表）
# 让轮换只改配置、不用碰数据：旧密文仍可解，新写入一律用当前主密钥。
import pytest
from cryptography.fernet import Fernet

from app.core import crypto
from app.core.crypto import EncryptedText, decrypt_value, encrypt_value


def _key() -> str:
    """生成一把合法 Fernet 主密钥（32 字节 urlsafe-base64）"""
    return Fernet.generate_key().decode()


@pytest.fixture
def keyring(monkeypatch):
    """切换主密钥/历史密钥并重置密钥环缓存（进程内惰性构建，需手动失效）"""

    def _apply(current: str = "", history: str = ""):
        monkeypatch.setattr(crypto.settings, "FIELD_ENCRYPTION_KEY", current)
        monkeypatch.setattr(crypto.settings, "FIELD_ENCRYPTION_KEYS", history)
        monkeypatch.setattr(crypto, "_fernets", None)

    return _apply


def test_current_key_roundtrip(keyring):
    keyring(current=_key())
    cipher = encrypt_value("sk-secret")
    assert cipher.startswith("gAAAAA")
    assert decrypt_value(cipher) == "sk-secret"


def test_history_key_decrypts_old_ciphertext(keyring):
    """轮换场景：旧主密钥加密的数据，换新主密钥后仍要能解开"""
    old_key = _key()
    keyring(current=old_key)
    old_cipher = encrypt_value("sk-old-secret")

    keyring(current=_key(), history=old_key)
    assert decrypt_value(old_cipher) == "sk-old-secret"


def test_rotate_uses_new_key_for_new_writes(keyring):
    """轮换后新写入必须用新主密钥（旧密钥解不开新密文，否则轮换等于没换）"""
    old_key = _key()
    new_key = _key()

    keyring(current=old_key)
    old_cipher = encrypt_value("sk-old-secret")

    keyring(current=new_key, history=old_key)
    new_cipher = encrypt_value("sk-new-secret")
    assert decrypt_value(new_cipher) == "sk-new-secret"

    # 新密文在"只有旧密钥"的环境里解不开——证明它确实是用新主密钥写的
    keyring(current=old_key, history="")
    assert decrypt_value(new_cipher) == ""


def test_undecryptable_returns_empty_not_ciphertext(keyring):
    """解不开时返回空串：绝不能把密文当明文透传给上游（会变成 401 噪音）"""
    keyring(current=_key())
    cipher = encrypt_value("sk-secret")
    keyring(current=_key())
    assert decrypt_value(cipher) == ""


def test_plaintext_passes_through(keyring):
    keyring(current=_key())
    assert decrypt_value("sk-legacy-plaintext") == "sk-legacy-plaintext"


def test_keyring_dedup_and_order(keyring, monkeypatch):
    k1, k2 = _key(), _key()
    monkeypatch.setattr(crypto.settings, "FIELD_ENCRYPTION_KEY", k1)
    monkeypatch.setattr(crypto.settings, "FIELD_ENCRYPTION_KEYS", f"{k2}, {k1} ,{k2}")
    monkeypatch.setattr(crypto, "_fernets", None)
    assert crypto._load_fernet_keys() == [k1, k2]


def test_ciphertext_not_double_encrypted(keyring):
    """已是密文的值原样落库，避免二次加密把历史密文变成垃圾"""
    keyring(current=_key())
    cipher = encrypt_value("sk-secret")
    assert EncryptedText().process_bind_param(cipher, None) == cipher


def test_production_requires_explicit_encryption_key(keyring):
    """生产环境不允许用源码里公开的占位 SECRET_KEY 派生加密密钥"""
    keyring(current="")
    if crypto.settings.APP_ENV == "production":
        assert crypto.settings.FIELD_ENCRYPTION_KEY, "生产环境必须显式配置 FIELD_ENCRYPTION_KEY"
        assert crypto.settings.SECRET_KEY != "your-secret-key-change-in-production"
