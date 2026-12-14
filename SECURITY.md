# Security Policy

## Supported versions

Only the latest release of ml-linter receives security fixes.

## Reporting a vulnerability

Please **do not open a public issue**.
Use GitHub's private reporting instead:
[Report a vulnerability](https://github.com/lokmen-abid/ml-linter/security/advisories/new)

You should receive an answer within 15 days as maximum.

## Design note

ml-linter only parses code with Python's `ast` module.
It never executes, imports or evaluates the files it analyzes.