import pytest

from encrypted_vision.cli import parser, run
from encrypted_vision.ingest import create_key, read_key


def call(*args):
    return run(parser().parse_args([str(arg) for arg in args]))


def test_keygen_refuses_to_destroy_existing_key(tmp_path):
    key = tmp_path / "keys" / "data.key"
    call("keygen", "--key-file", key)
    original = read_key(key)
    assert len(original) == 32
    with pytest.raises(FileExistsError):
        create_key(key)
    assert read_key(key) == original
    key.write_bytes(b"x" * 33)
    with pytest.raises(ValueError):
        read_key(key)
