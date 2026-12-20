[中文](CONTRIBUTING.zh-TW.md)

# Contributing

Contributions are welcome under the project's license, the Apache License 2.0 (see `LICENSE`). Your contribution is
licensed under it as section 5 of that license says; there is no separate contributor agreement to sign.

## Small changes and large ones

A small change, such as a typo, a correction to a document or a plain bug fix, can come straight as a pull request.
For anything larger (a new feature, support for a new kind of hardware, a change to how the engine, the wire format or
an interface works, or anything that takes more than a day or two to write), open an issue first with the
**Proposal** form and wait for a maintainer's answer before you start. The engine has to give the same text on every
kind of hardware, so a change that looks simple can need a different design, and talking first keeps your work from
being written twice.

## How a pull request goes in

Fork `fjotur/fjotur`, make the change on a branch of your fork, and open the pull request against `main`.

Fjotur is developed in another repository, and the public `main` is made from it, so a pull request is not merged with
GitHub's button. A maintainer reads it, takes its commits into the development repository and runs the tests there. Your
commits then appear on the public `main` under your name, with your sign-off and a link to the pull request, and the
pull request is closed with those commits named. GitHub shows it as closed, not as merged.

## Sign-off (DCO)

Every commit carries a `Signed-off-by` line, which certifies the Developer Certificate of Origin 1.1 (the text is in
`DCO`, unchanged from <https://developercertificate.org/>): that you wrote the change, or otherwise have the right to
submit it under this license.

    git commit -s

adds the line from your `user.name` and `user.email`. It has to carry the same address as the commit's author. The sign-off is kept in the project's history for good, as the
certificate's point (d) says; a GitHub no-reply address is fine.

## Before you send a change

- Run the tests that touch what you changed (`uv run pytest tests/<file>.py`).
- Code you did not write yourself comes in only under a license compatible with Apache 2.0, with its notice kept, and
  is named in the pull request.
- No credentials, personal data or paths of your own machine in code, tests or commit messages.
- The documents in `docs/` come in two languages: English in `name.md`, Traditional Chinese in `name.zh-TW.md`, with the
  same sections in the same order. A change to one goes into the other in the same commit. A new document comes in both.
