# Security Policy

Nebulith runs code and handles data on research and enterprise infrastructure, so security reports are treated as the highest priority.

## Reporting a vulnerability

Do not open a public issue. Report privately through the repository's **Security → Report a vulnerability** form. Include the affected version, steps to reproduce and the impact you observed.

## Supported versions

| Version | Security fixes |
| --- | --- |
| 1.x | The latest minor release |
| 0.x | No longer supported; upgrade to 1.x |

## Scope

In scope: the control plane, agent, runner, CLI, desktop shell, installers and the job spec parser. Examples include credential exposure, command injection, path traversal, authentication bypass and unsafe deserialization.

The built-in plugins are in scope: the torchtitan and Megatron-LM engines and the Lambda Cloud provider, including how cloud instances are reached and stopped.

Out of scope: vulnerabilities in third-party models or datasets that users choose to load, the documented risk of enabling `trust_remote_code`, and third-party plugins, which run with the permissions of the process that loads them.
