"""Zstandard 兼容层：优先使用 Python 3.14+ 标准库 `compression.zstd`，自动回退到 `zstandard`。"""

from __future__ import annotations

import io
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

_BACKEND: str
try:
    from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]

    _BACKEND = "stdlib"
except ImportError:
    _stdlib_zstd = None
    try:
        import zstandard as _third_party_zstd  # type: ignore[import-untyped]

        _BACKEND = "zstandard"
    except ImportError:
        _third_party_zstd = None
        _BACKEND = "none"


def backend_name() -> str:
    """返回当前生效的 zstd 实现后端名称。"""
    return _BACKEND


def compress(data: bytes, level: int = 3) -> bytes:
    """使用指定压缩等级压缩字节串。"""
    if _BACKEND == "stdlib":
        return _stdlib_zstd.compress(data, level=level)
    if _BACKEND == "zstandard":
        cctx = _third_party_zstd.ZstdCompressor(level=level)
        return cctx.compress(data)
    raise RuntimeError("未找到可用的 zstd Python 后端（需要 Python 3.14+ 或安装 zstandard 包）。")


def decompress(data: bytes) -> bytes:
    """解压 zstd 压缩字节串。"""
    if _BACKEND == "stdlib":
        return _stdlib_zstd.decompress(data)
    if _BACKEND == "zstandard":
        dctx = _third_party_zstd.ZstdDecompressor()
        return dctx.decompress(data)
    raise RuntimeError("未找到可用的 zstd Python 后端（需要 Python 3.14+ 或安装 zstandard 包）。")


@contextmanager
def open_zstd_read(path: str | Path) -> Iterator[BinaryIO]:
    """以流式二进制方式打开 `.zstd` 文件（支持 stdlib / zstandard / 系统 zstd 命令回退）。"""
    p = Path(path)
    if _BACKEND == "stdlib":
        with _stdlib_zstd.open(p, "rb") as fh:
            yield fh
        return

    if _BACKEND == "zstandard":
        dctx = _third_party_zstd.ZstdDecompressor()
        with p.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as reader:
            yield io.BufferedReader(reader)
        return

    try:
        proc = subprocess.Popen(
            ["zstd", "-dc", str(p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "未找到可用的 zstd Python 后端（Python 3.14+ 或 zstandard 包），且系统 PATH 中不存在 `zstd` 可执行文件。"
        ) from exc
    assert proc.stdout is not None
    assert proc.stderr is not None
    user_exc: BaseException | None = None
    try:
        yield proc.stdout
    except BaseException as exc:
        user_exc = exc
        raise
    finally:
        proc.stdout.close()
        stderr_bytes = b""
        if user_exc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stderr.close()
        else:
            stderr_bytes = proc.stderr.read()
            proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"zstd 解压子进程失败 (exit={rc}): {err_msg or '未知错误'}")
