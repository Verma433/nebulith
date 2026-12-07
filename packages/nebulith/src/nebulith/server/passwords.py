import base64
import hashlib
import hmac
import secrets
import unicodedata
from functools import cache
from pathlib import Path

SCRYPT_N = 2**17
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32
MIN_LENGTH = 12
MAX_LENGTH = 128
SCHEME = "scrypt"

COMMON_PASSWORDS = frozenset(
    {
        "000000000000",
        "111111111111",
        "123123123123",
        "123456789012",
        "1234567890ab",
        "123456789abc",
        "1q2w3e4r5t6y",
        "1qaz2wsx3edc",
        "abc123456789",
        "abcd12345678",
        "abcdefghijkl",
        "administrator",
        "changeme1234",
        "changemenow!",
        "football1234",
        "iloveyou1234",
        "letmein12345",
        "letmeinplease",
        "monkey123456",
        "nebulith1234",
        "nebulithadmin",
        "passw0rd1234",
        "password1234",
        "password123!",
        "password12345",
        "passwordpassword",
        "q1w2e3r4t5y6",
        "qazwsxedcrfv",
        "qwerty123456",
        "qwertyuiop12",
        "qwertyuiopasdf",
        "starwars1234",
        "sunshine1234",
        "superman1234",
        "trustno11234",
        "welcome12345",
        "welcome123456",
        "zaq12wsxcde3",
    }
)


class PasswordRejectedError(ValueError):
    pass


class PasswordPolicy:
    """ASVS 2.1: length limits, no composition rules, and a list of passwords to refuse."""

    def __init__(self, blocklist: Path | None = None) -> None:
        extra: set[str] = set()
        if blocklist is not None:
            text = blocklist.read_text(encoding="utf-8", errors="replace")
            extra = {line.strip().casefold() for line in text.splitlines() if line.strip()}
        self._refused = COMMON_PASSWORDS | extra

    def check(self, password: str, username: str) -> None:
        normalized = _normalized(password)
        if len(normalized) < MIN_LENGTH:
            raise PasswordRejectedError(f"passwords need at least {MIN_LENGTH} characters")
        if len(normalized) > MAX_LENGTH:
            raise PasswordRejectedError(f"passwords have at most {MAX_LENGTH} characters")
        folded = normalized.casefold()
        if len(set(folded)) == 1 or folded in self._refused:
            raise PasswordRejectedError("this password is too common; choose another")
        if username and username.casefold() in folded:
            raise PasswordRejectedError("the password must not contain the username")


def hash_password(password: str) -> str:
    n = SCRYPT_N
    salt = secrets.token_bytes(SALT_BYTES)
    key = _derive(password, salt, n, SCRYPT_R, SCRYPT_P)
    return "$".join((SCHEME, str(n), str(SCRYPT_R), str(SCRYPT_P), _b64(salt), _b64(key)))


def verify_password(password: str, encoded: str | None) -> bool:
    """Constant work whether or not there is a hash, so missing accounts cannot be told apart."""
    if encoded is None:
        _derive(password, b"\0" * SALT_BYTES, SCRYPT_N, SCRYPT_R, SCRYPT_P)
        return False
    try:
        scheme, n, r, p, salt, key = encoded.split("$")
        if scheme != SCHEME:
            return False
        expected = base64.b64decode(key)
        actual = _derive(password, base64.b64decode(salt), int(n), int(r), int(p))
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


def needs_rehash(encoded: str) -> bool:
    parts = encoded.split("$")
    return (
        len(parts) != 6 or parts[0] != SCHEME or not parts[1].isdigit() or int(parts[1]) < SCRYPT_N
    )


def _derive(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        _normalized(password).encode(),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=_memory(n, r),
        dklen=KEY_BYTES,
    )


@cache
def _memory(n: int, r: int) -> int:
    return 2 * 128 * r * n + 1024 * 1024


def _normalized(password: str) -> str:
    return unicodedata.normalize("NFKC", password)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
