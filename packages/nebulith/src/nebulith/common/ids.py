import os
import time
import uuid

_RAND_A_BITS = 12
_RAND_B_BITS = 62


def new_id() -> str:
    timestamp_ms = time.time_ns() // 1_000_000
    entropy = int.from_bytes(os.urandom(10))
    rand_a = entropy >> (80 - _RAND_A_BITS)
    rand_b = entropy & ((1 << _RAND_B_BITS) - 1)
    value = (timestamp_ms & ((1 << 48) - 1)) << 80 | 0x7 << 76 | rand_a << 64 | 0b10 << 62 | rand_b
    return str(uuid.UUID(int=value))
