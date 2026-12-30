# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| Latest stable release | Yes |
| Latest commit on `develop` | Yes |
| Older tags and forks | No |

## Reporting a vulnerability

Do not report security issues in public issues, pull requests or discussions.

Use "Report a vulnerability" on the Security tab of this repository.

Include as much of this as you can:

- The affected component, and the commit or tag you tested.
- What it takes to trigger the issue: role, settings, environment variables, and whether a login is needed.
- Steps to reproduce it and a minimal proof of concept.
- The impact you observed: which data was exposed or changed, and which boundary was crossed.

Do not include real credentials or personal data, and test only on your own installation.

## Known limitations

These are limits of the design and not vulnerabilities:

- There is no sandbox. Tools and the file given with `--tools` run with the permissions of the user.
- `--mode full-auto` runs every tool without asking.
- Chats are stored locally as plain text. Use `--no-log` to turn this off.

These are vulnerabilities, so please report them: a tool that should be asked about runs without approval, a tool runs with other arguments than the approved ones, or a key is written to a saved chat or a packed file.

## Response times

| Stage | Target |
|---|---|
| Acknowledgement | 3 working days |
| First assessment and severity | 7 days |
| Fix for high and critical severity | 30 days |
| Fix for medium and low severity | 90 days |

If a fix cannot be finished in time, we tell you why and agree on a new date.

## Disclosure

- We follow coordinated disclosure: do not publish details until a fix is released or 90 days have passed since the report, whichever comes first.
- After the fix is released, a GitHub Security Advisory lists the affected versions, the fixed version and any workaround.
- Reporters are credited by name unless they ask to stay anonymous.
