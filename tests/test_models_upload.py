import hashlib
import pathlib

import pytest

from fjotur.models import upload

REV = "a" * 40
APACHE = "\n                                 Apache License\n                           Version 2.0, January 2004\n"
MIT = "MIT License\n\nCopyright (c) 2026 Someone\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"


class Source:
    """The original's repository: its declared license and its LICENSE file."""

    def __init__(self, tmp_path, license="apache-2.0", text=APACHE):
        tmp_path.mkdir(exist_ok=True)
        self.declared, self.file = license, tmp_path / "LICENSE"
        self.file.write_text(text, encoding="utf-8")

    def license(self, repo, revision):
        return self.declared

    def download(self, repo, name, revision):
        assert name == "LICENSE" and revision == REV
        return self.file if self.file.exists() else None


class Target:
    """The organisation's side: what was made and committed, and the hash it reports back."""

    def __init__(self, reported=None):
        self.made, self.committed, self.reported_sha = [], [], reported

    def make_private(self, repo):
        self.made.append(repo)

    def commit(self, repo, files, message):
        self.committed = [(name, path.read_bytes()) for name, path in files]
        return "c" * 40

    def reported(self, repo, commit, name):
        data = dict(self.committed)[name]
        return self.reported_sha or hashlib.sha256(data).hexdigest(), len(data)


def whole(tmp_path):
    path = tmp_path / "o--m.npz"
    path.write_bytes(b"integer model")
    return path, len(b"integer model"), hashlib.sha256(b"integer model").hexdigest()


def test_the_card_says_where_the_file_came_from_how_it_was_made_and_its_license():
    text = upload.card("Qwen/Qwen2.5-1.5B-Instruct", REV, "Qwen--Qwen2.5-1.5B-Instruct.npz", 1790043158, "d" * 64, 1024, 64)
    assert text.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen2.5-1.5B-Instruct\nbase_model_relation: quantized\n")
    assert f"/tree/{REV})" in text and "1,790,043,158 bytes (1.7 GiB)" in text and "d" * 64 in text
    assert "per run of 1024 columns (`values.run`), and mixed in blocks of 64 columns" in text
    unmixed = upload.card("o/m", REV, "o--m.npz", 1, "d" * 64, 512, 0)
    assert "per run of 512 columns (`values.run`);\nthe setting is recorded in the file." in unmixed and "values.mix" not in unmixed
    assert "`LICENSE` is Qwen's, copied unchanged" in text


class Quantized:
    """A repository of files someone quantized an original into: its declared license and what it reports of a file."""

    def __init__(self, license="apache-2.0", sha256="e" * 64):
        self.declared, self.sha256, self.asked = license, sha256, []

    def license(self, repo, revision):
        return self.declared

    def reported(self, repo, revision, name):
        self.asked.append((repo, revision, name))
        return self.sha256, 123


def test_a_file_made_of_someone_elses_quantized_file_says_so_on_its_card(tmp_path):
    """The card names the quantized file, its repository's commit and the sha256 that repository reports, and says
    the weights are that file's; the license is checked there as well, and the hash is the repository's word."""
    there = Quantized()
    made_of = upload.quantized_source(there, "someone/M-GGUF", "b" * 40, "M-Q3_K_M.gguf")
    assert made_of == upload.MadeOf("someone/M-GGUF", "b" * 40, "M-Q3_K_M.gguf", "e" * 64) and there.asked == [("someone/M-GGUF", "b" * 40, "M-Q3_K_M.gguf")]
    text = upload.card("Qwen/M", REV, "Qwen--M.npz", 1, "d" * 64, 32, 0, made_of)
    assert "Not from the original weights directly, but from `M-Q3_K_M.gguf` of\n[someone/M-GGUF](https://huggingface.co/someone/M-GGUF/tree/" + "b" * 40 + ")" in text
    assert "e" * 64 in text and "in which someone had quantized them" in text and "not quantized a second time" in text and "What it keeps in floating point" in text
    assert "Apache 2.0, the license of the original model and of someone/M-GGUF. `LICENSE` is Qwen's, copied unchanged" in text
    assert "From the original weights at the commit above" not in text and "per run of 32 columns" in text
    assert f"(its configuration and license at commit `{REV[:12]}`; its weights from a quantized file, below), converted" in text
    plain = upload.card("Qwen/M", REV, "Qwen--M.npz", 1, "d" * 64, 32, 0)
    assert f"(commit `{REV[:12]}`), converted" in plain
    assert "From the original weights at the commit above" in plain and "Apache 2.0, the license of the original model. `LICENSE`" in plain
    with pytest.raises(SystemExit, match="not one of apache-2.0, mit"):
        upload.quantized_source(Quantized(license="other"), "someone/M-GGUF", "b" * 40, "M-Q3_K_M.gguf")
    with pytest.raises(SystemExit, match="reports no sha256"):
        upload.quantized_source(Quantized(sha256=None), "someone/M-GGUF", "b" * 40, "M-Q3_K_M.gguf")
    path, size, sha = whole(tmp_path)
    target = Target()
    upload.upload(target, Source(tmp_path), "o/m", REV, path, org="fjotur", size=size, sha256=sha, run=32, mix=0, workdir=tmp_path, made_of=made_of)
    assert "M-Q3_K_M.gguf" in dict(target.committed)["README.md"].decode()


def test_a_model_no_release_offers_is_not_said_to_be_fetched_by_fjotur(tmp_path, monkeypatch):
    said = "No released version of Fjotur offers this model yet."
    plain, text = (upload.card("o/m", REV, "o--m.npz", 1, "d" * 64, 1024, 64, not_offered=each) for each in (None, f" {said} "))
    assert "Fjotur fetches it itself" in plain and "The measurements are in Fjotur's README." in plain
    assert "fetches" not in text and "README" not in text and f"measured so far.\n\n{said}\n\n| File |" in text
    path, size, sha = whole(tmp_path)
    for write, what in ((upload.upload, path), (upload.recard, path.name)):
        target = Target()
        monkeypatch.setattr(target, "reported", lambda repo, commit, name: (sha, size))
        write(target, Source(tmp_path), "o/m", REV, what, org="f", size=size, sha256=sha, run=1024, mix=64, workdir=tmp_path, not_offered=said)
        assert said in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_what_is_known_of_a_file_beyond_the_measured_conversations_is_on_its_card(tmp_path):
    known = ["Of its tokens, 54 are read otherwise than the original reads them.", "  A second thing.  "]
    text = upload.card("o/m", REV, "o--m.npz", 1, "d" * 64, 1024, 64, known=known)
    plain = upload.card("o/m", REV, "o--m.npz", 1, "d" * 64, 1024, 64)
    differs, license = text.index("## How it differs from the original"), text.index("## License")
    assert differs < text.index(known[0]) < text.index("A second thing.") < license  # (each a paragraph of that section)
    assert "\n\n" + known[0] + "\n\nA second thing.\n\n## License" in text
    assert text.replace("\n\n" + known[0] + "\n\nA second thing.", "") == plain  # (and nothing else on the card changes)
    path, size, sha = whole(tmp_path)
    target = Target()
    upload.upload(target, Source(tmp_path), "o/m", REV, path, org="f", size=size, sha256=sha, run=1024, mix=64,
                  workdir=tmp_path, known=known[:1])
    assert known[0] in dict(target.committed)["README.md"].decode()


def test_card_license_and_file_go_up_in_one_commit_to_a_private_repository(tmp_path):
    path, size, sha = whole(tmp_path)
    target = Target()
    repo, commit = upload.upload(target, Source(tmp_path), "o/m", REV, path, org="g", size=size, sha256=sha, run=1024,
                                 mix=64, workdir=tmp_path)
    assert (repo, commit) == ("g/m-integer", "c" * 40)
    assert target.made == ["g/m-integer"]
    assert [name for name, _ in target.committed] == ["README.md", "LICENSE", "o--m.npz"]
    assert dict(target.committed)["LICENSE"] == APACHE.encode()


def test_a_second_file_of_a_model_goes_up_to_a_repository_named_apart(tmp_path):
    path, size, sha = whole(tmp_path)
    target = Target()
    repo, _ = upload.upload(target, Source(tmp_path), "o/m", REV, path, org="g", size=size, sha256=sha, run=1024,
                            mix=0, workdir=tmp_path, repo_name="m-integer-4bit")
    assert repo == "g/m-integer-4bit" and target.made == ["g/m-integer-4bit"]
    assert upload.repository("g", "o/m") == "g/m-integer"


def test_an_original_under_another_license_is_not_uploaded(tmp_path):
    path, size, sha = whole(tmp_path)
    target = Target()
    with pytest.raises(SystemExit, match="not one of apache-2.0, mit"):
        upload.upload(target, Source(tmp_path, license="other"), "o/m", REV, path, org="g", size=size, sha256=sha,
                      run=1024, mix=0, workdir=tmp_path)
    with pytest.raises(SystemExit, match="not the Apache License"):
        upload.upload(target, Source(tmp_path, text="Qwen RESEARCH LICENSE"), "o/m", REV, path, org="g", size=size,
                      sha256=sha, run=1024, mix=0, workdir=tmp_path)
    assert target.made == [] and target.committed == []


def test_an_original_that_only_declares_its_license_goes_up_with_the_licenses_own_text(tmp_path):
    """Some originals say "apache-2.0" on their card and keep no LICENSE file: the license's text goes up in its place,
    given from outside, and the card says whose it is; without that text, or with another, nothing goes up."""
    path, size, sha = whole(tmp_path)
    source = Source(tmp_path)
    source.file.unlink()
    standard = tmp_path / "apache.txt"
    standard.write_text(APACHE + "the rest of it", encoding="utf-8")
    target = Target()
    with pytest.raises(SystemExit, match="keeps no LICENSE file.*--license-text"):
        upload.upload(target, source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path)
    other = tmp_path / "other.txt"
    other.write_text("some other terms", encoding="utf-8")
    with pytest.raises(SystemExit, match="other.txt is not the Apache License 2.0 text"):
        upload.upload(target, source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path, standard=other)
    assert target.made == [] and target.committed == []
    upload.upload(target, source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path, standard=standard)
    committed = dict(target.committed)
    assert committed["LICENSE"] == standard.read_bytes()
    text = committed["README.md"].decode()
    assert "keeps no license file" in text and "Apache License 2.0's own text" in text and "copied unchanged" not in text
    theirs = upload.card("o/m", REV, "o--m.npz", 1, "d" * 64, 1024, 0)
    assert "`LICENSE` is o's, copied unchanged." in theirs and "keeps no license file" not in theirs
    # (An original that has the file is given its own, whatever text is offered beside it.)
    kept = Source(tmp_path, text=APACHE + "Copyright the original's")
    upload.upload(target, kept, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path, standard=standard)
    assert dict(target.committed)["LICENSE"] == (APACHE + "Copyright the original's").encode()


def test_a_hash_hugging_face_reports_differently_stops_before_pinning(tmp_path):
    path, size, sha = whole(tmp_path)
    with pytest.raises(SystemExit, match="do not pin it"):
        upload.upload(Target(reported="e" * 64), Source(tmp_path), "o/m", REV, path, org="g", size=size, sha256=sha,
                      run=1024, mix=0, workdir=tmp_path)


def test_the_settings_are_read_from_the_file(tmp_path):
    np = pytest.importorskip("numpy")
    mixed, plain, old = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    np.savez(mixed, **{"values.run": np.array([1024]), "values.mix": np.array([64]), "0.q.w": np.zeros(2)})
    np.savez(plain, **{"values.run": np.array([512])})
    np.savez(old, **{"0.q.w": np.zeros(2)})
    assert upload.settings_of(mixed) == (1024, 64) and upload.settings_of(plain) == (512, 0)
    with pytest.raises(SystemExit, match="no values.run"):
        upload.settings_of(old)


def test_a_card_written_again_goes_up_alone_and_the_file_is_checked_unchanged(tmp_path):
    class There(Target):
        """A repository that already holds the file: a commit of the card alone leaves it as it was."""

        def __init__(self, data, reported=None):
            super().__init__(reported)
            self.data = data

        def commit(self, repo, files, message):
            self.repo = repo
            return super().commit(repo, files, message)

        def reported(self, repo, commit, name):
            assert name == "o--m.npz"
            return self.reported_sha or hashlib.sha256(self.data).hexdigest(), len(self.data)

    path, size, sha = whole(tmp_path)
    target = There(path.read_bytes())
    source = Source(tmp_path / "theirs")
    repo, commit = upload.recard(target, source, "o/m", REV, path.name, org="f", size=size, sha256=sha, run=1024, mix=64,
                                 workdir=tmp_path)
    assert (repo, commit, target.repo) == ("f/m-integer", "c" * 40, "f/m-integer")
    assert target.made == [] and [name for name, _ in target.committed] == ["README.md"]
    assert dict(target.committed)["README.md"].decode() == upload.card("o/m", REV, path.name, size, sha, 1024, 64)
    with pytest.raises(SystemExit, match="do not pin it"):
        upload.recard(There(path.read_bytes(), reported="e" * 64), source, "o/m", REV, path.name, org="f", size=size,
                      sha256=sha, run=1024, mix=64, workdir=tmp_path)
    source.file.unlink()  # an original that keeps no license file: the card written again says whose text LICENSE is
    declared = There(path.read_bytes())
    upload.recard(declared, source, "o/m", REV, path.name, org="f", size=size, sha256=sha, run=1024, mix=64, workdir=tmp_path)
    assert dict(declared.committed)["README.md"].decode() == upload.card("o/m", REV, path.name, size, sha, 1024, 64,
                                                                           license_theirs=False)


def test_an_mit_original_goes_up_with_its_license_named_on_the_card(tmp_path):
    """MIT is accepted as well: the card declares it and says so, and the text checked is MIT's, not Apache's."""
    path, size, sha = whole(tmp_path)
    target = Target()
    upload.upload(target, Source(tmp_path, license="mit", text=MIT), "o/m", REV, path, org="g", size=size, sha256=sha,
                  run=1024, mix=0, workdir=tmp_path)
    committed = dict(target.committed)
    assert committed["LICENSE"] == MIT.encode()
    text = committed["README.md"].decode()
    assert text.startswith("---\nlicense: mit\n") and "MIT, the license of the original model. `LICENSE` is o's" in text
    with pytest.raises(SystemExit, match="not the MIT License text"):
        upload.upload(Target(), Source(tmp_path, license="mit", text=APACHE), "o/m", REV, path, org="g", size=size,
                      sha256=sha, run=1024, mix=0, workdir=tmp_path)


def test_an_mit_original_with_no_license_file_needs_mits_text_given(tmp_path):
    path, size, sha = whole(tmp_path)
    source = Source(tmp_path, license="mit")
    source.file.unlink()
    with pytest.raises(SystemExit, match="declares mit and keeps no LICENSE file.*MIT License's text.*--license-text"):
        upload.upload(Target(), source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path)
    apache = tmp_path / "apache.txt"
    apache.write_text(APACHE, encoding="utf-8")
    with pytest.raises(SystemExit, match="apache.txt is not the MIT License text"):
        upload.upload(Target(), source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path,
                      standard=apache)
    given = tmp_path / "mit.txt"
    given.write_text(MIT, encoding="utf-8")
    target = Target()
    upload.upload(target, source, "o/m", REV, path, org="g", size=size, sha256=sha, run=1024, mix=0, workdir=tmp_path, standard=given)
    assert "so `LICENSE` here is the MIT License's own text" in dict(target.committed)["README.md"].decode()


def test_a_file_made_of_a_quantized_file_under_another_accepted_license_says_both():
    made_of = upload.quantized_source(Quantized(license="mit"), "someone/M-GGUF", "b" * 40, "M-Q4_K_M.gguf")
    text = upload.card("Qwen/M", REV, "Qwen--M.npz", 1, "d" * 64, 32, 0, made_of)
    assert "Apache 2.0, the license of the original model; someone/M-GGUF is MIT." in text
