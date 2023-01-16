"""Local and S3 object I/O for encrypted splits. Object names are generated internally."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


class Store:
    """Construct in the process that performs I/O. Boto clients cannot span workers."""

    def __init__(self, root: str):
        root = os.fspath(root)
        self.client = None
        if root.startswith("s3://"):
            import boto3

            url = urlsplit(root)
            if not url.netloc or url.query or url.fragment or "@" in url.netloc:
                raise ValueError("expected s3://bucket[/prefix] without credentials or query")
            self.bucket = url.netloc
            self.prefix = url.path.strip("/")
            self.client = boto3.client("s3")
        elif "://" in root:
            raise ValueError("use a local path or s3://bucket[/prefix]")
        else:
            self.root = Path(root).resolve()

    def _key(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("split path escapes dataset root")
        return path

    def put(self, name: str, data: bytes) -> None:
        if self.client is not None:
            self.client.put_object(Bucket=self.bucket, Key=self._key(name), Body=data)
            return

        path = self._path(name)
        path.parent.mkdir(exist_ok=True, parents=True)
        # Readers should see either the old manifest or the fully written new one.
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(data)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def get(self, name: str, size: int) -> bytes:
        if self.client is not None:
            obj = self.client.get_object(Bucket=self.bucket, Key=self._key(name))
            with closing(obj["Body"]) as body:
                if obj["ContentLength"] != size:
                    raise ValueError("unexpected encrypted object length")
                payload = body.read()
        else:
            with self._path(name).open("rb") as stream:
                payload = stream.read(size + 1)
        if len(payload) != size:
            raise ValueError("unexpected encrypted object length")
        return payload
