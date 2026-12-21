# pi-multi-codex

Multi-account OpenAI Codex routing extension for pi.

## Install

```bash
pi install npm:@ravshansbox/pi-multi-codex
```

Add `-l` to install it in project settings.

## Usage

Pi loads the extension from `./index.ts`. Run `/multi-codex` in the TUI to add Codex accounts, switch between them, or remove old ones. In other modes, `/multi-codex` shows an error instead.

For example, if the active Codex account hits a usage limit during a session, the extension can switch to another saved account and resend the latest user message as a follow-up.

## Configuration

Set `MULTI_CODEX_DEBUG=1` to print debug logs to stderr.

## Development

```bash
pnpm install
pnpm run check
```

## Releases

A push to `main` that passes the release checks creates a release, even for docs or CI changes. Features and breaking changes keep their usual version bumps; other changes get a patch release. Rapid pushes can be combined into one release.
