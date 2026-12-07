# ADR-0019: Server mode with accounts, roles, an audit log and shared targets

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Until v0.2 the control plane has one user. It trusts whoever holds the session token that `nebulith serve` prints, and that person may do everything. v0.3 makes Nebulith serve a team or an institution:

- **ADM-2:** multi-user server mode with local accounts.
- **ADM-3:** roles (admin, maintainer, user, viewer) and permissions per project.
- **ADM-5:** an immutable audit log of logins, job submissions, data access and exports.
- **ADM-7:** administrators register compute targets and share them with groups.
- **SEC-6:** server mode follows OWASP ASVS Level 2.

Single sign-on (ADM-4) and the PostgreSQL deployment follow in iteration 15. They build on the accounts and sessions decided here.

## Decision

### Two modes, one code path

- **Single-user mode** stays the default and is what the desktop app starts. The session token stands for a built-in administrator named `local`. Nothing changes for desktop users.
- **Multi-user mode** starts with `nebulith serve --multi-user`. Every request then needs an account, through a browser session or an API token. The session token is not used.
- **One authorization path.** Both modes go through the same checks. In single-user mode the principal is simply an administrator. So the rules are exercised by every test, not only the multi-user ones.

### Accounts and groups

- **Users** have a username, a display name, an instance role, a password hash and an active flag.
  - Usernames are immutable. Runs, presets and audit entries refer to them.
  - Accounts are deactivated, never deleted, so ownership and the audit log stay meaningful.
- **Passwords** follow ASVS 2.1:
  - at least 12 and at most 128 characters, with no composition rules;
  - refused when they appear in a list of common passwords; administrators can add their own list with `--password-blocklist`;
  - hashed with scrypt (N=2¹⁷, r=8, p=1, 16-byte salt) from the standard library, with the parameters stored in the hash so they can be raised later.
- **Groups** have a name, a description and members. The built-in group `everyone` contains every active user and has no stored members.
- **The first administrator** is created on the server machine with `nebulith users add NAME --role admin`. The same command group lists users and resets passwords, so a locked-out administrator is never stuck.

### Roles

| Instance role | May |
| --- | --- |
| **admin** | Everything: users, groups, targets and the audit log. Acts as maintainer in every project. |
| **maintainer** | Create projects, becoming their maintainer. |
| **user** | Submit personal runs, and work in the projects they belong to. |
| **viewer** | Read the projects they belong to. Never changes anything, whatever their project role. |

| Project role | May |
| --- | --- |
| **viewer** | See the project, its runs with their metrics, logs, checkpoints, presets and models. |
| **user** | Also submit runs and create presets in the project. Control their own runs and change their own presets. Use the playground. |
| **maintainer** | Also edit the project, manage its members, control any of its runs, and change any of its presets and models. |

- **Membership.** Users and groups are members of a project with one role each. A user's project role is the highest of their own membership and their groups' memberships.
- **Personal items.** Runs and presets without a project belong to their owner. Only the owner and administrators see them.
- **Hidden means not found.** A run, project, preset or model the caller cannot see answers 404, so its existence does not leak. A visible item the caller may not change answers 403.
- **Implicit projects.** Submitting a run to a project that does not exist creates it only for maintainers and administrators.

### Shared targets

- **Administrators manage targets.** Only they add, edit, remove, trust and install engines on targets.
- **Sharing.** A target is shared with groups, `everyone` included. Its users may submit runs, browse files, inspect data and models, and read hardware and estimates. A new target, and the built-in `local` target in multi-user mode, is shared with nobody until an administrator chooses.
- **Data roots.** An administrator may give a shared target a list of folders. Non-administrators can then only browse, inspect and train from paths under them, and paths containing `..` are refused. The check compares paths as text on the control plane, so a symbolic link inside a root can still lead out of it.
- **The real boundary.** Runs execute as the target's operating-system account. Groups that must not read each other's data need separate targets with separate accounts. Data roots narrow what the interface offers; they do not replace operating-system permissions.

### Sessions and API tokens

- **Browser sessions.**
  - `POST /auth/login` sets a `__Host-nebulith_session` cookie: `HttpOnly`, `Secure`, `SameSite=Strict`, `Path=/`.
  - The token is 256 random bits. The database stores only its SHA-256 hash.
  - Sessions end after 30 minutes without requests or 12 hours in total. Both limits are configurable.
  - Logging out, changing a password or deactivating an account ends the sessions.
- **CSRF.** Requests that change something with a session cookie must send the session's CSRF token in `X-CSRF-Token`. The token comes from the login response and `GET /auth/session`. With `SameSite=Strict` this is defence in depth.
- **WebSockets.** A WebSocket that authenticates with the cookie must come from an allowed origin: the server's own or one given with `--allow-origin`.
- **API tokens.** Users create personal tokens for scripts and the CLI, with a name and an optional expiry of at most a year.
  - Tokens start with `nbt_`, are shown once, and are stored as SHA-256 hashes.
  - They are sent as bearer tokens, carry the user's permissions, need no CSRF token, and stop working when the account is deactivated.
- **Login throttling.** Five failed logins for a username, or twenty from an address, within 15 minutes block further attempts from it for 15 minutes.
  - The answer never says whether the username exists.
  - A missing user costs the same scrypt work as a wrong password.
- **HTTPS.** `Secure` cookies need HTTPS, or `localhost`. Server mode is meant to sit behind a TLS reverse proxy (architecture §9.2).

### Audit log

- **Contents.** An append-only `audit_events` table records:
  - logins, failed logins and logouts;
  - account, group, membership, token and target changes;
  - run submissions and control;
  - data access: file browsing, dataset and model inspection, playground use;
  - exports, recorded when a run reports a registered model, with the run's owner as actor;
  - refused requests.
- **Fields.** Each entry has a sequence number, time, actor, action, resource, outcome, client address and details.
- **Immutable.**
  - No API changes or deletes entries.
  - Database triggers abort `UPDATE` and `DELETE` on the table, in SQLite and PostgreSQL.
  - Each entry stores the SHA-256 of the previous entry's hash and its own content. `GET /audit/verify` recomputes the chain and reports the first broken link, so editing the file behind the server's back is detected.
- **Access.** Only administrators read the log, through `GET /audit` with filters for actor, action and time.
- **Single-user mode** keeps the log too, with `local` as the actor.

### Where the checks live

- **One module.** `server.access` resolves the principal and decides every permission. API routers call it before touching a service, and services take a visibility filter for lists.
- **A test matrix.** It walks every route with an outsider account and asserts that nothing outside the public routes answers with someone else's data.

### API and UI

- **Authentication endpoints** under `/auth`: `GET /auth/session` (public), `POST /auth/login`, `POST /auth/logout`, `POST /auth/password`, and `/auth/tokens` (list, create, revoke).
- **Administration:**
  - `/users` and `/groups`, with group members;
  - `/projects/{name}/members`;
  - `/targets/{name}/access` for sharing and data roots;
  - `/audit` and `/audit/verify`.
- **Additions to existing responses.** Runs, presets and models report their `owner`. Projects report the caller's `role`.
- **UI.**
  - A sign-in page.
  - An account page with password change and API tokens.
  - Administration pages for users, groups and the audit log.
  - A members card on the project page and a sharing section on the targets page.
  - Controls the caller may not use are hidden.

## Consequences

- **Upgrading from single-user mode.** A database used in single-user mode can be opened in multi-user mode. Its existing runs and presets have no owner, so only administrators see them until they are moved into projects.
- **Scale.** Login throttling and the audit chain's lock live in the control plane's memory. Server mode therefore runs as a single control-plane process, which PRF-4 (100 runs, 50 users) allows.
- **Data isolation** on a shared target is only as strong as the target's operating-system account.
- **The common-password list** built in is short. Institutions with a breached-password corpus should pass it with `--password-blocklist`.
