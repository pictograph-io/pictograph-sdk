"""A model's program arrives as ONE ustar: checked by its SHA-256 and unpacked as plain files and folders under the
model's folder - an absolute path, a ``..``, a link (symbolic or hard), a device or a FIFO refuses the archive."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from pictograph.local import LocalInputError
from pictograph.local._artifacts import check_sha256, link_or_copy_tree, sha256_of, unpack


def _tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for info, data in members:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return path


def _file(name: str, data: bytes = b"x") -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def _of(name: str, kind: bytes, linkname: str = "") -> tuple[tarfile.TarInfo, None]:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    return info, None


def test_a_program_is_unpacked_as_its_files(tmp_path: Path) -> None:
    folder = tarfile.TarInfo("model.mlpackage")
    folder.type = tarfile.DIRTYPE
    archive = _tar(
        tmp_path / "a.tar",
        [
            _file("manifest.json", b"{}"),
            (folder, None),
            _file("model.mlpackage/Manifest.json", b'{"a": 1}'),
            _file("./model.mlpackage/Data/weights.bin", b"\x00" * 100),
            _file("reference/frame.png", b"png"),
        ],
    )
    written = unpack(archive, tmp_path / "out")
    assert sorted(written) == [
        "manifest.json",
        "model.mlpackage/Data/weights.bin",
        "model.mlpackage/Manifest.json",
        "reference/frame.png",
    ]
    assert (tmp_path / "out" / "model.mlpackage" / "Data" / "weights.bin").stat().st_size == 100
    assert oct((tmp_path / "out" / "manifest.json").stat().st_mode & 0o777) == "0o644"


@pytest.mark.parametrize(
    ("member", "words"),
    [
        (_file("/etc/passwd"), "absolute path"),
        (_file("../escape.txt"), "climbs out"),
        (_file("model.mlpackage/../../escape.txt"), "climbs out"),
        (_file("a\\b"), "not allowed"),
        (_of("link", tarfile.SYMTYPE, "/etc/passwd"), "link or a special file"),
        (_of("hard", tarfile.LNKTYPE, "manifest.json"), "link or a special file"),
        (_of("dev", tarfile.CHRTYPE), "link or a special file"),
        (_of("fifo", tarfile.FIFOTYPE), "link or a special file"),
    ],
)
def test_anything_but_a_plain_file_or_folder_under_it_refuses_the_archive(
    tmp_path: Path, member: tuple[tarfile.TarInfo, bytes | None], words: str
) -> None:
    archive = _tar(tmp_path / "bad.tar", [_file("manifest.json"), member])
    with pytest.raises(LocalInputError, match=words):
        unpack(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_a_path_named_twice_with_a_folder_is_refused(tmp_path: Path) -> None:
    folder = tarfile.TarInfo("x")
    folder.type = tarfile.DIRTYPE
    archive = _tar(tmp_path / "twice.tar", [(folder, None), _file("x", b"file over a folder")])
    with pytest.raises(LocalInputError, match="names one path twice"):
        unpack(archive, tmp_path / "out")


def test_something_that_is_not_a_whole_tar_is_refused(tmp_path: Path) -> None:
    (tmp_path / "junk.tar").write_bytes(b"not a tar at all" * 64)
    with pytest.raises(LocalInputError, match="not a tar archive"):
        unpack(tmp_path / "junk.tar", tmp_path / "out")
    whole = _tar(tmp_path / "whole.tar", [_file("big.bin", b"y" * 5000)]).read_bytes()
    (tmp_path / "cut.tar").write_bytes(whole[:1500])
    with pytest.raises(LocalInputError):
        unpack(tmp_path / "cut.tar", tmp_path / "out2")


def test_a_download_is_checked_by_its_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.part"
    path.write_bytes(b"program")
    digest = hashlib.sha256(b"program").hexdigest()
    assert sha256_of(path) == digest
    check_sha256(digest.upper(), "street's program")(path)
    with pytest.raises(LocalInputError, match="did not arrive whole"):
        check_sha256("0" * 64, "street's program")(path)


def test_a_kept_program_is_linked_not_copied(tmp_path: Path) -> None:
    source = tmp_path / "old"
    (source / "model.mlmodelc").mkdir(parents=True)
    (source / "model.mlmodelc" / "coremldata.bin").write_bytes(b"compiled")
    link_or_copy_tree(source, tmp_path / "new")
    kept = tmp_path / "new" / "model.mlmodelc" / "coremldata.bin"
    assert kept.read_bytes() == b"compiled"
    assert kept.stat().st_ino == (source / "model.mlmodelc" / "coremldata.bin").stat().st_ino


def test_a_sparse_member_or_an_archive_past_the_cap_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GNU sparse member unpacks to far more than the archive holds (2 KB wrote a 256 MiB file) and no program needs
    one; an archive whose files add up past the cap is refused before it fills the disk."""
    from pictograph.local import _artifacts

    sparse = tarfile.TarInfo("model.mlpackage/weights.bin")
    sparse.type = tarfile.GNUTYPE_SPARSE
    archive = tmp_path / "sparse.tar"
    with tarfile.open(archive, "w", format=tarfile.GNU_FORMAT) as tar:
        tar.addfile(sparse, io.BytesIO(b""))
    with pytest.raises(LocalInputError, match="sparse file") as refused:
        unpack(archive, tmp_path / "out")
    assert refused.value.code == "unsafe_artifact"

    monkeypatch.setattr(_artifacts, "MAX_UNPACKED_BYTES", 10)
    big = _tar(tmp_path / "big.tar", [_file("m/a.bin", b"12345678"), _file("m/b.bin", b"12345678")])
    with pytest.raises(LocalInputError, match="unpacks to more than") as capped:
        unpack(big, tmp_path / "out2")
    assert capped.value.code == "unsafe_artifact"
