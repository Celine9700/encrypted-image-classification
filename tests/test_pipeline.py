from pathlib import Path

import pytest
import torch
from PIL import Image

from encrypted_vision.cli import parser, predict, run
from encrypted_vision.data import EncryptedDataset
from encrypted_vision.ingest import create_key, digits, folders, read_key
from encrypted_vision.training import Config, evaluate, load_model, objective, train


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


def make_images(root: Path):
    for split in ("train", "val", "test"):
        for i, label in enumerate(("apple", "pear")):
            folder = root / split / label
            folder.mkdir(parents=True)
            image = Image.new("RGB", (12, 8), color=(10, 110 * i, 30))
            image.save(folder / "sample.png")


def test_rgb_cli_roundtrip(tmp_path):
    torch.set_num_threads(1)
    raw, vault = tmp_path / "source", tmp_path / "data"
    make_images(raw)
    key = tmp_path / "test.key"
    call("keygen", "--key-file", key)
    shared = ["--root", vault, "--key-file", key]
    counts = call("prepare", *shared, "--source", raw, "--size", 16, "--shard-size", 1)
    assert counts == {"train": 2, "val": 2, "test": 2}
    rows = list(EncryptedDataset(str(vault), "val", key=read_key(key)))
    assert [label for _, label in rows] == [0, 1]
    assert rows[1][0].shape == (3, 16, 16)
    assert rows[1][0][1, 8, 8].item() == pytest.approx(110 / 255)

    out = tmp_path / "run"
    report = call("train", *shared, "--model", "dual", "--epochs", 1, "--out", out)
    assert report["best_epoch"] == 1
    with pytest.raises(FileExistsError):
        call("train", *shared, "--out", out)
    checkpoint = out / "best.pt"
    metrics = call("test", *shared, "--checkpoint", checkpoint)
    assert metrics["samples"] == 2
    image = raw / "test/pear/sample.png"
    assert len(predict(checkpoint, image, False)["scores"]) == 2
    with pytest.raises(ValueError, match="poly"):
        predict(checkpoint, image, True)
    with pytest.raises(ValueError, match="poly"):
        call("compare", *shared, "--checkpoint", checkpoint, "--samples", 1)


def test_mismatched_class_names_fail_before_upload(tmp_path):
    raw = tmp_path / "source"
    make_images(raw)
    (raw / "test" / "grape").mkdir()
    vault = tmp_path / "data"
    with pytest.raises(ValueError, match="classes"):
        folders(raw, str(vault), bytes(32), channels=1, size=8, workers=1, shard_size=2)
    assert not vault.exists()


def test_distillation_does_not_backpropagate_to_teacher():
    student = torch.randn(3, 4, requires_grad=True)
    teacher = torch.randn(3, 4, requires_grad=True)
    y = torch.tensor([0, 1, 3])
    hard = objective(student, y, None, Config())
    torch.testing.assert_close(hard, objective(student, y, teacher, Config(alpha=0)))
    objective(student, y, teacher, Config()).backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_small_training_run_learns_from_digits(tmp_path):
    torch.set_num_threads(1)
    root = str(tmp_path / "digits")
    cpu = torch.device("cpu")
    key = bytes(range(32))
    assert digits(root, key) == {"train": 1257, "val": 270, "test": 270}
    teacher_run = tmp_path / "teacher"
    train(root, key, teacher_run, Config(model="resnet", epochs=1), cpu)
    cfg = Config(model="poly", epochs=5)
    run_dir = tmp_path / "student"
    result = train(root, key, run_dir, cfg, cpu, teacher_path=teacher_run / "best.pt")
    assert result["teacher"] == "resnet"
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    model, _ = load_model(run_dir / "best.pt", cpu)
    assert not model.training
    test = evaluate(root, key, run_dir / "best.pt", cpu, cfg)
    assert test["samples"] == 270
    assert 0.60 < test["macro_f1"] <= 1.0
    assert 0.60 < test["accuracy"] <= 1.0
