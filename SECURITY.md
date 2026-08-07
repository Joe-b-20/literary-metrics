# Security Policy

## Supported versions

This project is under active development (0.x). Security fixes land on `main`.

## Reporting a vulnerability

Please open a private GitHub security advisory on this repository, or email the
maintainer listed on the GitHub profile. Do not open a public issue for
unpatched vulnerabilities.

## Scope notes

- Book Analyzer is designed to run **locally**. Do not configure it to upload
  book text to third-party APIs unless you explicitly enable that path.
- Never commit EPUBs, `.env` files, model weights, or `outputs/` artifacts.
- Generated web gallery data under `web/public/data/` is gitignored for the
  same reason.
