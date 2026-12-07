# ADR-0020: Single sign-on, PostgreSQL and server deployment

- **Status:** Accepted
- **Date:** 2026-12-07

## Context

[ADR-0019](0019-server-mode-accounts-roles-and-audit.md) gave the server local accounts, roles and an audit log. Institutions also need:

- **ADM-4:** sign-in through their identity provider: OpenID Connect, SAML 2.0, or LDAP and Active Directory.
- **PostgreSQL** for a server that many people use, with backups and replication handled the way the institution already handles databases.
- **POR-2:** an OCI image and a Helm chart.

## Decision

### Providers are configured in a file

- `nebulith serve --multi-user --auth-config auth.yaml` reads a YAML file with `public_url`, `password_login` and a list of `providers`. Each provider has an `id`, a `kind` (`oidc`, `saml` or `ldap`), a `label` and a `mapping`.
- Secrets never appear in the file. It names environment variables instead: `client_secret_env` for OIDC, `bind_password_env` for LDAP (SEC-3).
- Unencrypted transport is refused when the file is read:
  - OIDC issuers, SAML sign-on URLs and `public_url` must use HTTPS, except on localhost.
  - LDAP must use `ldaps://` or StartTLS.
- The libraries (PyJWT, ldap3, signxml with lxml) are the optional extra `nebulith[sso]`. A server without single sign-on does not load them.
- `password_login: false` leaves only the providers.

### Identities are linked to accounts, not merged into them

- A new table `identities` maps (provider, subject) to a username.
  - The subject is the OIDC `sub`, the SAML NameID, or an LDAP attribute (the username attribute by default).
  - Usernames, display names and groups may change at the provider; the link does not.
- **First sign-in** creates the account (`source` = provider id, no password) when `mapping.allow_new_users` is true.
  - The username comes from the provider's username, lower-cased, with unsupported characters replaced by `-`.
- **Never take over an account.** If an account with that username already exists and is not linked, sign-in is refused. An administrator links it explicitly with `nebulith users link USER --provider ID --subject SUB`.
- **Roles and groups follow the provider when mapped.**
  - `mapping.roles` maps provider groups to instance roles; the highest match applies on every sign-in, otherwise `default_role`. A mapping never demotes the last active administrator.
  - `mapping.groups` maps provider groups to Nebulith groups. Membership of the mapped Nebulith groups is kept equal to the provider's; other groups are left alone.
  - Provider groups are compared case-insensitively, as given and as the CN of a distinguished name.

### OpenID Connect

- Authorization code flow with PKCE (S256), a `state` and a `nonce`.
- Discovery from `{issuer}/.well-known/openid-configuration`, whose `issuer` must equal the configured one.
- The client authenticates with HTTP Basic when a secret is configured, otherwise as a public client.
- The ID token's signature is checked against the provider's JWKS:
  - Only asymmetric algorithms are accepted, so never `none` or HMAC.
  - `iss`, `aud`, `exp`, `iat` and the nonce are checked, plus `azp` when there are several audiences.
- Missing claims are read from the userinfo endpoint, whose `sub` must match.

### SAML 2.0

- Nebulith is a service provider with the HTTP-Redirect binding for requests and HTTP-POST for responses. It publishes metadata at `/auth/saml/{id}/metadata`.
- **Signatures.** Responses are verified with signxml against the configured IdP certificate, with SHA-1 and HMAC refused.
- **Wrapping defence.** Every value is read from the element the signature covers. A response with more than one assertion, an encrypted assertion or a document type is refused, which closes signature-wrapping and entity-expansion attacks.
- **Checks on the assertion:**
  - the issuer;
  - `NotBefore` and `NotOnOrAfter`, with configurable clock skew;
  - the audience;
  - a bearer subject confirmation for this ACS URL;
  - `InResponseTo` equal to the request this browser started.
- Unsolicited (IdP-initiated) responses are refused.

### LDAP and Active Directory

- **Search, then bind.** A service account searches `user_base` with `user_filter`, where the username is escaped. Exactly one entry must match, and then Nebulith binds as that entry with the user's password.
- Empty passwords are refused before contacting the directory, because they would be an anonymous bind.
- LDAP sign-in uses the normal login endpoint with a `provider`, so throttling and the audit log apply unchanged.

### Sign-in requests are single-use and bound to the browser

- Starting OIDC or SAML stores a request in `sso_requests` and sets a short-lived cookie, `__Host-nebulith_sso`, holding a random value. The table keeps only a hash of that value, plus the state, nonce, PKCE verifier and the page to return to.
  - The cookie is `SameSite=None`, because SAML responses arrive by a cross-site POST. It is `Secure` and `HttpOnly` and lives 10 minutes.
- **The callback must present the cookie.** It claims (deletes) the request first, then checks state or `InResponseTo`. So a response replayed in another browser, or twice, fails.
- **Return path.** The page to return to must be a path on this server, which prevents open redirects.
- **Finishing.** After success the server answers with a small page that sets the `SameSite=Strict` session cookie and moves on with a meta refresh. Browsers would otherwise withhold a strict cookie from a redirect chain that a cross-site request started.

### PostgreSQL

- `--database-url` (or `NEBULITH_DATABASE_URL`) accepts `postgresql://`, `postgres://` and SQLite URLs, and picks the async driver: asyncpg (`nebulith[postgres]`) or aiosqlite.
- **Same migrations.** Alembic migrations run unchanged on both databases. The append-only audit triggers have a PostgreSQL version that also refuses `TRUNCATE`.
- **Audit writes from several processes.** On PostgreSQL they serialize on an advisory transaction lock, for example the server and `nebulith users`. On both databases a writer that loses a race for the next sequence number retries, so the chain stays unbroken.
- **Testing.** `pgserver` (dev only) starts a real PostgreSQL in tests on every platform.
  - `test_postgres.py` covers migrations against the models, triggers, concurrent writers and downgrade.
  - `pytest --postgres` runs every server test against PostgreSQL instead of SQLite.

### Image and chart

- **The image** is built from the lockfile with hashes required (`uv export --frozen`, `uv pip install --require-hashes`) and the extras `server`, `sso` and `postgres`.
  - It carries the web UI and runs as UID 10001 with `NEBULITH_HOME=/data` and `NEBULITH_MULTI_USER=1`.
  - It has a health check.
- **The chart** runs one replica with the `Recreate` strategy, because the run queue and the target connections live in the process.
  - The pod is non-root, with a read-only root filesystem, no capabilities, the `RuntimeDefault` seccomp profile and no service account token.
  - Data lives on a PVC that survives uninstalling the chart.
  - It uses PostgreSQL through a secret, renders the SSO configuration from values into a ConfigMap, and rolls the pod when that configuration changes.
- **Behind a proxy.** `--forwarded-allow-ips` trusts `X-Forwarded-For` and `-Proto` from the ingress, so throttling and the audit log see client addresses.

## Consequences

- An institution can deploy Nebulith with `helm install` and sign people in with its existing accounts. Local accounts remain as a break-glass path unless turned off.
- Single sign-on adds four optional dependencies. They are covered by tests that run real flows:
  - OIDC against a fake provider;
  - LDAP against ldap3's mock directory;
  - SAML responses signed with test certificates, including wrapping, tampering, expiry, audience, recipient and replay cases.
- Scaling out needs the run queue and target connections to move out of the process. Until then the chart pins one replica.
- SAML requests are unsigned, and encrypted assertions are not supported. IdPs that require either need a later change.
