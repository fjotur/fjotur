[中文](SECURITY.zh-TW.md)

# Security

## Reporting a problem

Use GitHub's private vulnerability reporting on this repository (the **Security** tab, then **Report a
vulnerability**) rather than a public issue, a pull request or a discussion. The report and what follows stay private
between you and the maintainers until a fix is out; we answer in that report.

Please include what you ran (the release, `fjotur version`, the systems involved), what you did, what happened, and
what you expected. A short script that shows it is the most useful thing you can send.

Test only against machines and pools that are yours. Don't send traffic to someone else's pool, and don't read, keep
or pass on anything that is not yours.

## Supported versions

Fixes go into the latest release. Update to it before reporting; a problem that is gone in the latest release is
already fixed.

## What counts

The trust model is in [docs/wire.md](docs/wire.md), sections 2 and 3.1: a connection is trusted once it has shown it
holds the pool's key, and before that nothing of the protocol is read. With that in mind, these are security
problems:

- Anything someone without a key can do to a device, the meeting point or the local page beyond being refused: read or
  change anything, make it run anything, crash it, or make it hold memory or threads for long.
- Anything a key holder with less trust can do beyond its role: an invite doing more than trade itself for a
  credential, a member reaching what its role does not see (docs/joining.md), a machine taken out of the pool still
  coming in.
- A device fetching or opening something it was not told to at start (weights not on its list, an address a request
  supplied).
- The local page or the HTTP entry answering someone it should not (another machine, another site in the browser).
- Credentials, tokens or prompts written where others can read them (logs, files with loose permissions, the wire
  without encryption).
- The install scripts or a release doing anything other than what they say.

These are not, by themselves: a holder of the pool's shared key doing what that key allows (it is trusted with the
whole pool, as docs/wire.md says), and anyone who can already run programs as your user on your machine.
