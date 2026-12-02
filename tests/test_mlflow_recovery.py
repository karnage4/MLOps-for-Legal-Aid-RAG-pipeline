"""Recovery secrets require authenticated encryption and a separate password."""

import pytest
from cryptography.exceptions import InvalidTag

from scripts.encrypt_mlflow_recovery import decrypt_recovery, encrypt_recovery


def test_recovery_roundtrip_randomization_and_wrong_password():
    data = b'{"mlflow-crypto-kek":"private-value","admin":"private-password"}'
    first = encrypt_recovery(data, "separate recovery passphrase")
    second = encrypt_recovery(data, "separate recovery passphrase")
    assert first != second
    assert b"private-value" not in first
    assert decrypt_recovery(first, "separate recovery passphrase") == data
    with pytest.raises(InvalidTag):
        decrypt_recovery(first, "wrong recovery passphrase")
