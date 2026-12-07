# Running Nebulith for a team

This guide is for administrators who run one Nebulith server that many people use. People using the desktop app on their own computer don't need it.

The server is the same program as the desktop app's background service, started in **multi-user mode**:
- everyone signs in, with a local account or through your identity provider;
- each project has members with roles;
- administrators decide who may use which compute target;
- every sign-in, change, run, data access and export is recorded in a tamper-evident audit log.

The design is in [ADR-0019](../02-design/adr/0019-server-mode-accounts-roles-and-audit.md) and [ADR-0020](../02-design/adr/0020-single-sign-on-postgresql-and-server-deployment.md).

## 1. Choose how to run it

| Option | When |
| --- | --- |
| **Helm chart** (`deploy/helm/nebulith`) | You have Kubernetes. Recommended |
| **Container image** (`Dockerfile`) | Docker or Podman on one host |
| **Python package** | A plain Linux host: `pip install "nebulith[server,sso,postgres]"` |

Whichever you choose:

- **Put HTTPS in front.** Session cookies are `Secure`, so browsers send them only over HTTPS (or to `localhost`). Use your ingress controller or reverse proxy, and pass `--forwarded-allow-ips` with the proxy's address, so the audit log and sign-in throttling see real client addresses.
- **Use PostgreSQL** for anything beyond a trial. SQLite works, but it lives on the server's disk and suits a single small team.
- **Keep the data folder.** It holds the SQLite database when you use it, the SSH host keys Nebulith trusts, and the agent's state. Put it on persistent storage.

## 2. Install with Helm

Build and push the image to your registry:

```sh
docker build -t registry.example.org/nebulith:1.0.0 .
docker push registry.example.org/nebulith:1.0.0
```

Create a values file:

```yaml
image:
  repository: registry.example.org/nebulith
publicUrl: https://nebulith.example.org
database:
  existingSecret: nebulith-database      # key "database-url": postgresql://user:pass@host/db
ingress:
  enabled: true
  className: nginx
  hosts:
    - host: nebulith.example.org
      paths: [/]
  tls:
    - secretName: nebulith-tls
      hosts: [nebulith.example.org]
```

Then install:

```sh
kubectl create secret generic nebulith-database \
  --from-literal=database-url='postgresql://nebulith:...@postgres.example.org/nebulith'
helm install nebulith deploy/helm/nebulith -f values.yaml
```

The chart runs one replica, because the run queue lives in the process. The pod runs as a non-root user with a read-only root filesystem, and the data volume is kept when the chart is uninstalled.

## 3. Or run the container

```sh
docker run -d --name nebulith -p 8470:8470 -v nebulith-data:/data \
  -e NEBULITH_DATABASE_URL='postgresql://nebulith:...@db/nebulith' \
  -e NEBULITH_FORWARDED_ALLOW_IPS=172.17.0.1 \
  nebulith:1.0.0
```

The image starts `nebulith serve --multi-user` with the web UI on port 8470. Point your reverse proxy at it.

## 4. Create the first administrator

```sh
kubectl exec -it deploy/nebulith -- nebulith users add admin --role admin
# or: docker exec -it nebulith nebulith users add admin --role admin
```

Sign in at your address. Then, under **Administration**:

- **Users:** add people, set roles, deactivate accounts, reset passwords.
- **Groups:** collect people who share targets or projects.
- **Targets:** add SSH or cluster targets, then **Share** each one with groups. Optionally limit it to data folders.
- **Audit log:** filter entries and verify the hash chain.

Roles:

| Role | May |
| --- | --- |
| Admin | Everything, including accounts, targets and the audit log |
| Maintainer | Create projects, and manage the projects they maintain |
| User | Run in projects where they are a user or maintainer, and in their personal space |
| Viewer | Read projects where they are a member |

Runs execute as the target's operating-system account, not as the person who started them. Groups that must not read each other's data need separate targets with separate accounts.

### Cluster targets

A cluster target is an SSH target whose agent can reach the scheduler. The spec's `resources.scheduler` then decides how runs are submitted ([job spec](../02-design/job-spec.md#5-cluster-variant)):

- **Slurm or PBS.** Point the target at a login node where `sbatch` or `qsub` work for the target's account. Put the runs directory on the filesystem the compute nodes share, in a path without spaces.
- **Kubernetes.** Point the target at a machine, or a pod, where `kubectl` works for the target's account and where the shared PersistentVolumeClaim is mounted at the path that the spec's `volumes` give.
  - Grant that account create, get and delete on `jobs` and `pytorchjobs`, and get and list on `pods`, in the run namespace.
  - Multi-node runs need the Kubeflow training operator.
  - The image must contain Nebulith with its engine extra.

### Cloud targets

A cloud target starts a GPU instance through a provider plugin when a run waits, and stops it when idle ([ADR-0029](../02-design/adr/0029-cloud-gpu-instances-through-provider-plugins.md)). In **Targets**, choose **Add target**, then **Cloud instances**.

- **Credentials.** Give the control plane the provider's key as an environment variable, never in the target's options. For the built-in Lambda Cloud provider, set `LAMBDA_API_KEY`. With Helm, fill it from a secret:

  ```yaml
  extraEnv:
    - name: LAMBDA_API_KEY
      valueFrom: {secretKeyRef: {name: lambda-cloud, key: api-key}}
  ```

- **Options.** For Lambda Cloud, `{"region": "us-east-1", "instance_type": "gpu_1x_a100"}`, with `file_systems` and `image_family` when needed.
- **Limits.** Set a price limit per hour and instance hours per month. User quotas on GPU hours apply as on any target.
- **Files.** Stopping an instance deletes its disks. Put the work folder on a persistent file system of the provider, such as a Lambda file system, or push results to the Hub.
- **Shutdowns.** Idle instances are stopped only while the control plane runs. Stop them from **Targets** before a planned shutdown.
- **Other providers.** Install their plugin package in the control plane's environment or image ([plugin guide](../02-design/plugins.md#cloud-providers)).

## 5. Sign in with your identity provider

Write an `auth.yaml` and start the server with `--auth-config auth.yaml`. With Helm, put the same content under `auth.config` in your values. Secrets never go in this file: name an environment variable and fill it from a Kubernetes secret with `extraEnv`.

```yaml
public_url: https://nebulith.example.org
password_login: true          # keep local accounts as a break-glass path
providers:
  - id: corp
    kind: oidc
    label: Company account
    issuer: https://login.example.org/realms/main
    client_id: nebulith
    client_secret_env: NEBULITH_OIDC_SECRET
    groups_claim: groups
    mapping:
      roles: {nebulith-admins: admin, ml-leads: maintainer}
      groups: {vision-researchers: vision}
      default_role: user

  - id: campus
    kind: saml
    label: University login
    idp_entity_id: https://idp.example.edu/idp/shibboleth
    idp_sso_url: https://idp.example.edu/idp/profile/SAML2/Redirect/SSO
    idp_certificate: /etc/nebulith/files/idp.pem
    username_attribute: urn:oid:0.9.2342.19200300.100.1.1   # uid
    groups_attribute: urn:oid:1.3.6.1.4.1.5923.1.1.1.7      # eduPersonEntitlement

  - id: ad
    kind: ldap
    label: Active Directory
    url: ldaps://dc1.example.org
    bind_dn: CN=nebulith-svc,OU=Service,DC=example,DC=org
    bind_password_env: NEBULITH_LDAP_PASSWORD
    user_base: OU=People,DC=example,DC=org
    user_filter: (sAMAccountName={username})
    username_attribute: sAMAccountName
    display_name_attribute: displayName
    subject_attribute: objectGUID
```

What to register at the provider:

| Kind | Register |
| --- | --- |
| OIDC | A confidential client with redirect URI `https://<address>/api/v1/auth/oidc/<id>/callback`, scopes `openid profile email`, plus a `groups` claim if you map groups |
| SAML | The service provider from `https://<address>/api/v1/auth/saml/<id>/metadata`. Sign responses or assertions; leave assertions unencrypted |
| LDAP | A read-only service account that can search the user base |

How accounts work with a provider:

- **First sign-in** creates an account named after the provider's username, lower-cased. Set `allow_new_users: false` under `mapping` to require an administrator to create accounts first.
- **No take-over.** An existing local account with the same name is never taken over. Link it with `nebulith users link alice --provider corp --subject <sub>`.
- **Roles and groups** in `mapping` follow the provider on every sign-in. Groups you don't map are left alone.
- **Passwords** of provider accounts are managed by the provider; the Account page says so.

## 6. Operate it

- **Backups.**
  - Back up the PostgreSQL database with your usual tools, or the data volume when using SQLite.
  - The audit log can't be edited through the database. The triggers refuse it, so restores are the only way to lose entries, and **Verify the chain** shows whether the log is intact.
- **Upgrades.** Install the new image or chart version. Database migrations run when the server starts.
- **Sessions.**
  - Sessions end after 30 idle minutes or 12 hours. Change this with `server.sessionIdleMinutes` and `server.sessionHours`, or the `--session-*` flags.
  - Deactivating an account ends its sessions at once.
  - Scripts use API tokens from the Account page.
- **Health.** `GET /api/v1/health` answers without signing in; the chart's probes use it.
- **E-mail notifications.** Runs whose spec lists `notifications.email` are announced by e-mail when they end. Configure SMTP with environment variables:

  | Variable | Meaning |
  | --- | --- |
  | `NEBULITH_SMTP_HOST` | Mail server; notifications are off without it |
  | `NEBULITH_SMTP_PORT` | Default 587 for `starttls`, 465 for `tls` |
  | `NEBULITH_SMTP_SECURITY` | `starttls` (default), `tls`, or `none` for a relay on the same machine |
  | `NEBULITH_SMTP_USERNAME`, `NEBULITH_SMTP_PASSWORD` | Sign-in, if the server needs one |
  | `NEBULITH_SMTP_FROM` | Sender address |
  | `NEBULITH_SMTP_ALLOWED_DOMAINS` | Comma-separated recipient domains; any domain when empty |
  | `NEBULITH_SMTP_PUBLIC_URL` | Address of the interface, for links to the run |

  Failed deliveries are logged and don't affect the run.
- **Quotas.** **Administration → Quotas** limits concurrent runs, GPU hours a month and storage for users and groups. A group's limits are shared by its members unless **Each member separately** is on; a quota on **Everyone** caps the whole server.
  - **New runs.** Runs over a concurrency or GPU-hour limit wait in the queue and say which quota holds them. Submissions are refused once storage, or GPU hours for GPU runs, are used up.
  - **Running runs.** They are never stopped.
  - **Usage.** Users see their usage on the Account page, and admins can look up anyone's.
  - **Freeing space.** **Delete checkpoints** or **Delete outputs** on a finished run frees space. Deleting outputs also removes the run's models from the registry.
  - **What counts.** GPU hours count the GPUs a run asked for while it was active. Storage counts the run folders on the targets, not datasets or cached base models.
- **Moving projects.** **Export** on a project downloads a bundle with its runs, event logs, presets and model records; **Import** on the Projects page creates the project on another server, optionally under a new name. Weights aren't in the bundle: their paths stay as references, so copy them separately if the new server can't reach the same storage. Members aren't exported; add them after importing.
