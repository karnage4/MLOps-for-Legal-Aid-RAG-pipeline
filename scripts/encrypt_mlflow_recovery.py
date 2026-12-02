"""Encrypt cloud recovery secrets using a separately held passphrase."""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


FORMAT = "legal-aid-rag-mlflow-recovery-v1"
ITERATIONS = 600_000


def _key(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS, dklen=32)


def encrypt_recovery(data: bytes, password: str) -> bytes:
    salt, nonce = os.urandom(16), os.urandom(12)
    ciphertext = AESGCM(_key(password, salt)).encrypt(nonce, data, FORMAT.encode())
    return json.dumps(
        {
            "format": FORMAT,
            "kdf": "PBKDF2-HMAC-SHA256",
            "iterations": ITERATIONS,
            "salt": base64.b64encode(salt).decode(),
            "nonce": base64.b64encode(nonce).decode(),
            "ciphertext": base64.b64encode(ciphertext).decode(),
        },
        indent=2,
    ).encode()


def decrypt_recovery(bundle: bytes, password: str) -> bytes:
    data = json.loads(bundle)
    if data.get("format") != FORMAT or data.get("iterations") != ITERATIONS:
        raise ValueError("Unsupported recovery bundle format")
    salt, nonce, ciphertext = (
        base64.b64decode(data[name], validate=True)
        for name in ("salt", "nonce", "ciphertext")
    )
    return AESGCM(_key(password, salt)).decrypt(nonce, ciphertext, FORMAT.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--decrypt", action="store_true")
    args = parser.parse_args()
    password = getpass.getpass("Recovery passphrase (keep separately from backup): ")
    if not args.decrypt:
        if len(password) < 16:
            parser.error("Use a recovery passphrase of at least 16 characters")
        if password != getpass.getpass("Confirm recovery passphrase: "):
            parser.error("Recovery passphrases did not match")
    source = args.source.read_bytes()
    result = (
        decrypt_recovery(source, password)
        if args.decrypt
        else encrypt_recovery(source, password)
    )
    if not args.decrypt and decrypt_recovery(result, password) != source:
        raise RuntimeError("Recovery bundle verification failed")
    with args.destination.open("xb") as stream:
        stream.write(result)
    print(f"Verified recovery bundle written to {args.destination}")


if __name__ == "__main__":
    main()
