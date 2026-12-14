"""The owner's half of a release: check what CI built against the owner's own build, sign it, publish it.

    python3 install/sign_release.py v1.5.0 --key ~/.ssh/fjotur-release

CI builds a pushed tag into a draft release, which nobody can install. This downloads that draft's files, builds the
same tag again here from a clean export of the tagged commit (the wheel, the source archive and the installers come
out byte for byte the same wherever they are built), and stops at the first file that differs: signing CI's files
without looking would make whoever took over CI the publisher. When all agree, it writes the release's manifest,
signs it with the owner's key (its passphrase; a hardware key: touch it, give its PIN), checks that signature as an installer will, and only
then attaches the manifest and its signature and publishes the release.

Needs git, uv, gh (logged in to the repository) and ssh-keygen; for a hardware key, one with FIDO2 support (OpenSSH's
own, from Homebrew on a Mac; the one macOS ships cannot use a FIDO2 key).
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from fjotur import release_manifest, signed  # noqa: E402

MANIFEST = "manifest.json"


def differences(theirs: pathlib.Path, ours: pathlib.Path) -> list[str]:
    """Each way the files CI built (``theirs``) are not the ones built here (``ours``); none: the same."""
    their_names = {p.name for p in theirs.iterdir() if p.is_file()}
    our_names = {p.name for p in ours.iterdir() if p.is_file()}
    said = [f"{name}: built by CI, not here" for name in sorted(their_names - our_names)]
    said += [f"{name}: built here, not by CI" for name in sorted(our_names - their_names)]
    said += [f"{name}: not the same bytes" for name in sorted(their_names & our_names)
             if (theirs / name).read_bytes() != (ours / name).read_bytes()]
    return said


# The Python both builds run under, CI's and the owner's, as release.yml says too: the source archive is compressed by
# it, and 3.14 and 3.15 compress the same tar differently.
BUILD_PYTHON = "3.14.5"


def build(repository: pathlib.Path, tag: str, out: pathlib.Path, run=subprocess.run) -> None:
    """Build ``tag`` into ``out`` as CI does, from the tagged commit alone (nothing uncommitted can get in)."""
    with tempfile.TemporaryDirectory() as folder:
        source = pathlib.Path(folder) / "source"
        source.mkdir()
        archive = pathlib.Path(folder) / "source.tar"
        run(["git", "-C", str(repository), "archive", "--format=tar", "-o", str(archive), f"{tag}^{{commit}}"], check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        run(["uv", "build", "-q", "--managed-python", "--python", BUILD_PYTHON, "-o", str(out)], cwd=source, check=True)
        run([sys.executable, str(source / "install" / "release.py"), "--tag", tag, "--out", str(out)], check=True)
    (out / ".gitignore").unlink(missing_ok=True)  # uv writes one into a new output folder; it is not a release file


def ssh_keygen() -> str:
    for found in ("/opt/homebrew/bin/ssh-keygen", "/usr/local/bin/ssh-keygen", shutil.which("ssh-keygen")):
        if found and pathlib.Path(found).exists():
            return found
    raise SystemExit("no ssh-keygen found")


def main(argv=None, run=subprocess.run, now=time.time) -> int:
    parser = argparse.ArgumentParser(description="Check, sign and publish a release CI drafted.")
    parser.add_argument("tag", help="the release's tag, v<version>")
    parser.add_argument("--key", required=True, type=pathlib.Path, help="the owner's signing key (its handle file)")
    parser.add_argument("--repository", type=pathlib.Path, default=HERE.parent, help="this repository's checkout")
    parser.add_argument("--channel", default="stable")
    parser.add_argument("--keep", type=pathlib.Path, help="keep the files here (default: a temporary folder)")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as folder:
        work = args.keep or pathlib.Path(folder)
        theirs, ours = work / "ci", work / "here"
        theirs.mkdir(parents=True, exist_ok=True)
        ours.mkdir(parents=True, exist_ok=True)
        run(["gh", "release", "download", args.tag, "--dir", str(theirs), "--clobber"], cwd=args.repository, check=True)
        for name in (MANIFEST, MANIFEST + ".sig"):  # a draft signed before and then changed is checked afresh
            (theirs / name).unlink(missing_ok=True)
        build(args.repository, args.tag, ours, run=run)
        found = differences(theirs, ours)
        if found:
            print("not signed: what CI built is not what was built here", *found, sep="\n  ", file=sys.stderr)
            return 1
        files = {p.name: p.read_bytes() for p in sorted(ours.iterdir()) if p.is_file()}
        manifest = release_manifest.write(args.tag.removeprefix("v"), files, channel=args.channel, now=now())
        (work / MANIFEST).write_bytes(manifest)
        (work / (MANIFEST + ".sig")).unlink(missing_ok=True)
        print(f"{len(files)} files are the same here as CI built them; signing their manifest (touch the key, give its PIN)")
        run([ssh_keygen(), "-Y", "sign", "-f", str(args.key), "-n", release_manifest.NAMESPACE, str(work / MANIFEST)], check=True)
        signature = (work / (MANIFEST + ".sig")).read_text()
        trusted = [signed.public_key(line) for line in release_manifest.TRUSTED]
        try:
            signed.verify(signature, manifest, release_manifest.NAMESPACE, trusted)
        except signed.Bad as e:
            print(f"not published: the signature is not one an installer takes ({e})", file=sys.stderr)
            return 1
        run(["gh", "release", "upload", args.tag, str(work / MANIFEST), str(work / (MANIFEST + ".sig")), "--clobber"],
            cwd=args.repository, check=True)
        run(["gh", "release", "edit", args.tag, "--draft=false"], cwd=args.repository, check=True)
        print(f"{args.tag} is published, signed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
