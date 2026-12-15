"""Put a whole-number model's file on Hugging Face, in a repository of its own, so new machines can download it.

    uv run --group torch python -m fjotur.models.upload Qwen/Qwen2.5-1.5B-Instruct --revision <commit> \
        --whole FILE.npz --measured REPORT.json [--org fjotur]
    ... --whole FILE.npz --card-only (--measured REPORT.json | --not-measured) [--message TEXT]
        [--made-of REPO --made-of-revision <commit> --made-of-file NAME.gguf]

The repository is ``<org>/<model>-integer`` and holds three files in one commit: a model card, the original model's
LICENSE (unchanged) and the file. It is made private; making it public is a separate step, taken when the project goes
public, and does not change the commit. Only a model whose original is Apache 2.0 is uploaded: the license is read from
the original repository at the pinned commit, not assumed. After the upload the sha256 Hugging Face reports is checked
against the file's. Then pin it: ``python -m fjotur.models.pin ... --whole-repo <repo> --whole-revision <commit>``.

``--measured``: what ``reference/integer_quality_positions.py`` wrote (its ``--out``) of this file set against the
original at every position of the same texts. The card then says what was found, in counts; a report of a file with
another sha256 is refused, and a file does not go up without one. A file that went up before it was measured has its
card written again (``--card-only``) with the report, or with ``--not-measured``: the card then says the file has
not been measured, in place of how near the original it is.

``--made-of``: the file was not made of the original's own weights but of a file someone else had quantized them
into (a GGUF). The card then names that file, its repository's commit and the sha256 Hugging Face reports for it, and
that repository must be Apache 2.0 as well.

The token is Hugging Face's own: ``HF_TOKEN_PATH`` names the file it is in. Nothing here reads or prints its value.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass

from .catalog import Measured
from .pin import COMMIT, _sha256_of_file, measured_of

LICENSE = "apache-2.0"


def settings_of(npz: pathlib.Path) -> tuple[int, int]:
    """The conversion's settings recorded in the file: values.run, and values.mix (0 when the values were not mixed)."""
    import numpy as np

    with zipfile.ZipFile(npz) as z:
        names = set(z.namelist())
    with np.load(npz, allow_pickle=False) as arrays:
        run = int(arrays["values.run"][0]) if "values.run.npy" in names else 0
        mix = int(arrays["values.mix"][0]) if "values.mix.npy" in names else 0
    if not run:
        raise SystemExit(f"{npz} has no values.run: it is not a whole-number model this version runs")
    return run, mix


@dataclass(frozen=True)
class MadeOf:
    """A file someone else quantized the original's weights into, which the whole-number file was made of: its
    repository, that repository's commit, the file's name and the sha256 the repository reports for it."""

    repo: str
    revision: str
    name: str
    sha256: str


def quantized_source(source, repo: str, revision: str, name: str) -> MadeOf:
    """The quantized file a whole-number file was made of, after checking its repository is Apache 2.0 too; its
    sha256 is what the repository reports at that commit, not what anyone says."""
    declared = source.license(repo, revision)
    if declared != LICENSE:
        raise SystemExit(f"{repo} is licensed {declared!r}, not {LICENSE}: a file made of it is not uploaded; "
                         "read its license and decide by hand")
    sha256, _ = source.reported(repo, revision, name)
    if not sha256:
        raise SystemExit(f"{repo} at {revision[:12]} reports no sha256 for {name}: the card could not say what the file was made of")
    return MadeOf(repo, revision, name, sha256)


def differs(measured: Measured | None) -> str:
    """What the card says of how near the file is to the original: what was measured of this file, in counts, or that
    it has not been measured. Nothing is said of a file from what was found of another."""
    if measured is None:
        return ("The integer model is not the floating-point one it was made from, so for the same prompt it does not always\n"
                "choose the tokens the original would. How often has not been measured for this file.")
    return ("The integer model is not the floating-point one it was made from, so for the same prompt it does not always\n"
            f"choose the tokens the original would. This file and the original each read the same {measured.texts} conversations, written in\n"
            f"the model's own chat format, and were set side by side at every position: at {measured.same:,} of {measured.positions:,} positions\n"
            f"({measured.same / measured.positions:.1%}) both gave the same most likely next token, and at {measured.answer_same:,} of the {measured.answer_positions:,} where the model\n"
            f"would be writing its last answer ({measured.answer_same / measured.answer_positions:.1%}). Their distributions over the next token were {measured.apart:.4f} nats\n"
            "apart on average. The conversations were read, not written by the model: this says how alike the two compute a\n"
            "given text, not how often a whole answer comes out the same. " + read_with(measured))


def read_with(measured: Measured) -> str:
    """Which weights read the conversations as the original, as the card says it: the measurement is against those."""
    if measured.original is None:
        return "Which weights read them as the original was not recorded."
    names = ", ".join(f"`{name}`" for name, _ in measured.original.files)
    return f"The weights that read them as the original: {measured.original.weights} ({names})."


def card(original: str, revision: str, path: str, size: int, sha256: str, run: int, mix: int, made_of: MadeOf | None = None,
         measured: Measured | None = None, known: Sequence[str] = (), license_theirs: bool = True) -> str:
    """The model card: what the file is, where it came from, how it was made, how near the original it was found
    (``measured``: of this very file, or None), what is known of it that those conversations do not show
    (``known``: a sentence each, as written), its license (``license_theirs``: ``LICENSE`` is the original
    repository's own file; otherwise that repository only declares the license and the file is the license's text)."""
    if measured is not None and measured.sha256 != sha256:
        raise ValueError(f"what was measured is of a file with sha256 {measured.sha256[:12]}, not of this one ({sha256[:12]})")
    model = original.split("/")[1]
    mixing = (f", and mixed in blocks of {mix} columns before they are narrowed (`values.mix`);\nboth settings are"
              if mix else ";\nthe setting is")
    owner = original.split("/")[0]
    at = f"commit `{revision[:12]}`" if made_of is None else f"its configuration and license at commit `{revision[:12]}`; its weights from a quantized file, below"
    if made_of is None:
        made = "From the original weights at the commit above, by Fjotur's reference conversion (`reference/` in the Fjotur\nrepository, which also defines the model step by step)."
        licensed = "Apache 2.0, the license of the original model."
    else:
        made = (f"Not from the original weights directly, but from `{made_of.name}` of\n"
                f"[{made_of.repo}](https://huggingface.co/{made_of.repo}/tree/{made_of.revision}) (commit `{made_of.revision[:12]}`, sha256\n"
                f"`{made_of.sha256}`), in which {made_of.repo.split('/')[0]} had quantized them. The weights that file keeps in blocks are\n"
                "taken block by block, the small numbers as they stand there and their scales as whole numbers: they are\n"
                "not quantized a second time. What it keeps in floating point, and the rest of the model, is made into whole\n"
                "numbers by Fjotur's reference conversion (`reference/` in the Fjotur repository, which also defines the model\n"
                "step by step).")
        licensed = f"Apache 2.0, the license of the original model and of {made_of.repo}."
    file = (f"`LICENSE` is {owner}'s, copied unchanged." if license_theirs else
            f"{owner} declares it on the model's card and keeps no license file\nin its repository, so `LICENSE` here is the Apache License 2.0's own text.")
    limits = "".join(f"\n\n{sentence.strip()}" for sentence in known)
    return f"""---
license: {LICENSE}
base_model: {original}
base_model_relation: quantized
tags:
- fjotur
- integer
---

# {model}, integer model for Fjotur

[{original}](https://huggingface.co/{original}/tree/{revision}) ({at}), converted to the integer model that
[Fjotur](https://github.com/fjotur/fjotur) runs. Fjotur pools your own machines to run one model across
them; its engines compute this model with whole numbers only, so for the same request they have written the same text
on every kind of device measured so far. The measurements are in Fjotur's README.

You don't need to download this by hand: Fjotur fetches it itself, pinned to a commit of this repository and to the
sha256 below.

| File | Size | sha256 |
| --- | --- | --- |
| `{path}` | {size:,} bytes ({size / 2**30:.1f} GiB) | `{sha256}` |

## How it was made

{made} The values going into the model's large sums are 8-bit, scaled
per run of {run} columns (`values.run`){mixing} recorded in the file. The file is a NumPy `.npz` archive and has no executable content.

## How it differs from the original

{differs(measured)}{limits}

## License

{licensed} {file} The only change made is the
conversion described above.
"""


def original_license(source, original: str, revision: str, standard: pathlib.Path | None = None) -> tuple[pathlib.Path, bool]:
    """The license file that goes up with the model, after checking the original is Apache 2.0 (otherwise stop), and
    whether it is the original's own: its LICENSE at ``revision``, or, where the original declares the license on its
    card and keeps no such file, ``standard`` (the Apache License's text, which the license asks to be given along)."""
    declared = source.license(original, revision)
    if declared != LICENSE:
        raise SystemExit(f"{original} is licensed {declared!r}, not {LICENSE}: its integer model is not uploaded; "
                         "read its license and decide by hand")
    path, theirs = source.download(original, "LICENSE", revision), True
    if path is None:
        if standard is None:
            raise SystemExit(f"{original} declares {LICENSE} and keeps no LICENSE file at {revision[:12]}: give the "
                             "Apache License's text to go up in its place (--license-text)")
        path, theirs = standard, False
    if "Apache License" not in path.read_text(encoding="utf-8")[:300]:
        raise SystemExit(f"{original}'s LICENSE at {revision[:12]} is not the Apache License text" if theirs else
                         f"{path} is not the Apache License text")
    return path, theirs


def upload(target, source, original: str, revision: str, whole: pathlib.Path, *, org: str, size: int, sha256: str,
           run: int, mix: int, workdir: pathlib.Path, made_of: MadeOf | None = None, measured: Measured | None = None,
           known: Sequence[str] = (), standard: pathlib.Path | None = None) -> tuple[str, str]:
    """Make the private repository, put card, license and file in it in one commit, check the hash it reports.
    ``source`` reads the original; ``target`` writes to ``org`` (``HuggingFace`` below, or a stand-in); ``standard``
    is the license's text for an original that keeps no license file (``original_license``). Returns the repository
    and the commit."""
    license_file, theirs = original_license(source, original, revision, standard)
    repo = f"{org}/{original.split('/')[1]}-integer"
    readme = workdir / "README.md"
    readme.write_text(card(original, revision, whole.name, size, sha256, run, mix, made_of, measured, known, theirs), encoding="utf-8")
    target.make_private(repo)
    commit = target.commit(repo, [("README.md", readme), ("LICENSE", license_file), (whole.name, whole)],
                           f"Integer model of {original}, for Fjotur")
    reported, reported_size = target.reported(repo, commit, whole.name)
    if reported != sha256 or reported_size != size:
        raise SystemExit(f"{repo} at {commit[:12]} reports {reported} ({reported_size} bytes), not {sha256} ({size}): "
                         "do not pin it")
    return repo, commit


def recard(target, source, original: str, revision: str, path: str, *, org: str, size: int, sha256: str, run: int, mix: int,
           workdir: pathlib.Path, made_of: MadeOf | None = None, measured: Measured | None = None,
           known: Sequence[str] = (), message: str = "Model card written again") -> tuple[str, str]:
    """Write the card again in a repository already made, for example once the file has been measured against the
    original: one commit with ``README.md`` only (``message`` says why), then check the file there still has the hash
    the catalog pins. Whose text ``LICENSE`` there is, the card says by whether ``source`` has the original's own.
    Returns the repository and the commit."""
    repo = f"{org}/{original.split('/')[1]}-integer"
    readme = workdir / "README.md"
    theirs = source.download(original, "LICENSE", revision) is not None
    readme.write_text(card(original, revision, path, size, sha256, run, mix, made_of, measured, known, theirs), encoding="utf-8")
    commit = target.commit(repo, [("README.md", readme)], message)
    reported, reported_size = target.reported(repo, commit, path)
    if reported != sha256 or reported_size != size:
        raise SystemExit(f"{repo} at {commit[:12]} reports {reported} ({reported_size} bytes) for {path}, not {sha256} "
                         f"({size}): do not pin it")
    return repo, commit


class HuggingFace:
    """Hugging Face as the source of an original and the target of an upload. ``token=False`` reads anonymously (the
    originals are public); otherwise the token is the one ``HF_TOKEN_PATH`` names."""

    def __init__(self, token=None):
        from huggingface_hub import HfApi

        self._api = HfApi(token=token)

    def license(self, repo: str, revision: str):
        return getattr(self._api.model_info(repo, revision=revision).card_data, "license", None)

    def download(self, repo: str, name: str, revision: str) -> pathlib.Path | None:
        """The file, or None where the repository has none of that name at ``revision``."""
        from huggingface_hub.errors import EntryNotFoundError

        try:
            return pathlib.Path(self._api.hf_hub_download(repo, name, revision=revision))
        except EntryNotFoundError:
            return None

    def make_private(self, repo: str) -> None:
        self._api.create_repo(repo, repo_type="model", private=True, exist_ok=True)

    def commit(self, repo: str, files: list[tuple[str, pathlib.Path]], message: str) -> str:
        from huggingface_hub import CommitOperationAdd

        operations = [CommitOperationAdd(name, str(path)) for name, path in files]
        return self._api.create_commit(repo, operations=operations, commit_message=message).oid

    def reported(self, repo: str, commit: str, name: str) -> tuple[str | None, int]:
        info = self._api.model_info(repo, revision=commit, files_metadata=True)
        there = {f.rfilename: f for f in info.siblings}[name]
        return (there.lfs.sha256 if there.lfs else None), there.size


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Upload a whole-number model's file to Hugging Face.")
    parser.add_argument("original", help="the original model's repository, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", required=True, help="the original's commit the file was made from")
    parser.add_argument("--whole", type=pathlib.Path, required=True, help="the whole-number model's file")
    parser.add_argument("--org", default="fjotur")
    parser.add_argument("--card-only", action="store_true",
                        help="the repository already holds the file: write only the card again")
    parser.add_argument("--message", default="Model card written again", help="with --card-only: what the commit says")
    how_near = parser.add_mutually_exclusive_group(required=True)
    how_near.add_argument("--measured", type=pathlib.Path, help="what reference/integer_quality_positions.py wrote of this file set against the original (its --out)")
    how_near.add_argument("--not-measured", action="store_true", help="with --card-only: the file there has not been set against the original, and its card says so")
    parser.add_argument("--known", action="append", default=[], metavar="SENTENCE",
                        help="something known of this file that the measured conversations do not show, as the card is to say it (once for each)")
    parser.add_argument("--license-text", type=pathlib.Path,
                        help="the Apache License's text, to go up as LICENSE where the original declares the license on its card and keeps no such file")
    parser.add_argument("--made-of", help="the repository of a quantized file the whole-number file was made of, where it was not made of the original's own weights")
    parser.add_argument("--made-of-revision", help="that repository's commit")
    parser.add_argument("--made-of-file", help="the quantized file's name there")
    args = parser.parse_args(argv)
    if not COMMIT.fullmatch(args.revision):
        raise SystemExit(f"{args.revision!r} is not a commit: name one (40 hex digits), never a branch")
    of = (args.made_of, args.made_of_revision, args.made_of_file)
    if any(of) and not (all(of) and COMMIT.fullmatch(args.made_of_revision)):
        raise SystemExit("--made-of, --made-of-revision (a commit, 40 hex digits) and --made-of-file go together")
    import tempfile

    run, mix = settings_of(args.whole)
    size, sha256 = args.whole.stat().st_size, _sha256_of_file(args.whole)
    if args.not_measured and not args.card_only:
        raise SystemExit("a file goes up with what was measured of it against the original (--measured): --not-measured is for the card of one already there")
    measured = measured_of(args.measured, sha256) if args.measured else None
    made_of = quantized_source(HuggingFace(token=False), *of) if all(of) else None
    if args.card_only:
        with tempfile.TemporaryDirectory() as workdir:
            repo, commit = recard(HuggingFace(), HuggingFace(token=False), args.original, args.revision, args.whole.name, org=args.org,
                                  size=size, sha256=sha256, run=run, mix=mix, workdir=pathlib.Path(workdir), made_of=made_of,
                                  measured=measured, known=args.known, message=args.message)
        print(f"wrote the card of {repo} at {commit}; {args.whole.name} is unchanged; pin --whole-revision {commit}")
        return
    with tempfile.TemporaryDirectory() as workdir:
        repo, commit = upload(HuggingFace(), HuggingFace(token=False), args.original, args.revision, args.whole, org=args.org, size=size,
                              sha256=sha256, run=run, mix=mix, workdir=pathlib.Path(workdir), made_of=made_of, measured=measured,
                              known=args.known, standard=args.license_text)
    print(f"uploaded {args.whole.name} to {repo} at {commit} (private); pin it with --whole-repo {repo} "
          f"--whole-revision {commit} --measured {args.measured}")


if __name__ == "__main__":
    main()
