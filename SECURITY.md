# Security Policy

Nebulith runs code and handles data on research and enterprise infrastructure, so security reports are treated as the highest priority.

## Reporting a vulnerability

Do not open a public issue. Report privately through the repository's **Security → Report a vulnerability** form. Include the affected version, steps to reproduce and the impact you observed.

## Scope

In scope: the control plane, agent, runner, CLI, desktop shell, installers and the job spec parser. Examples include credential exposure, command injection, path traversal, authentication bypass and unsafe deserialization.

Out of scope: vulnerabilities in third-party models or datasets that users choose to load, and the documented risk of enabling `trust_remote_code`.
