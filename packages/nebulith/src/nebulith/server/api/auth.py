import html
from typing import Annotated
from urllib.parse import parse_qs

from fastapi import APIRouter, Path, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse

from nebulith.server.access import ForbiddenError, Principal
from nebulith.server.accounts import InvalidCredentialsError
from nebulith.server.api.caller import CallerDep, client_address
from nebulith.server.audit import AuditOutcome
from nebulith.server.auth import UnauthenticatedError
from nebulith.server.errors import ConflictError, TooManyAttemptsError
from nebulith.server.schemas import (
    ApiTokenCreated,
    ApiTokenIn,
    ApiTokenOut,
    AuthMode,
    LoginRequest,
    PasswordChange,
    SessionOut,
    SessionUser,
)
from nebulith.server.services import Services, services
from nebulith.server.sessions import SESSION_COOKIE, ActiveSession
from nebulith.server.sso.config import PROVIDER_ID_PATTERN
from nebulith.server.sso.identity import ExternalIdentity, SsoError
from nebulith.server.sso.service import BINDING_COOKIE, REQUEST_SECONDS, Finished

public = APIRouter(prefix="/auth", tags=["auth"])
router = APIRouter(prefix="/auth", tags=["auth"])
ProviderId = Annotated[str, Path(pattern=PROVIDER_ID_PATTERN)]
MAX_FORM_BYTES = 512 * 1024
PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


@public.get("/session")
async def get_session(request: Request) -> SessionOut:
    context = services(request)
    mode = AuthMode.MULTI if context.auth.multi_user else AuthMode.SINGLE
    try:
        principal = await context.auth.authenticate(request)
    except UnauthenticatedError:
        return _with_providers(context, SessionOut(mode=mode))
    return _with_providers(
        context, _session_out(mode, principal, await context.auth.session(request))
    )


@public.post("/login")
async def login(payload: LoginRequest, request: Request, response: Response) -> SessionOut:
    context = services(request)
    if not context.auth.multi_user:
        raise ConflictError("this server runs in single-user mode; use its access token")
    address = client_address(request)
    name = payload.username.strip().lower()
    key = f"{payload.provider}:{name}" if payload.provider else name
    actor = key[:64]
    if context.throttle.blocked(key, address):
        await context.audit.record(
            actor,
            "auth.login_failed",
            outcome=AuditOutcome.DENIED,
            address=address,
            details={"reason": "too many attempts"},
        )
        raise TooManyAttemptsError("too many failed sign-ins; try again in 15 minutes")
    try:
        username = await _password_sign_in(context, payload, name)
    except (InvalidCredentialsError, SsoError) as exc:
        context.throttle.failed(key, address)
        await context.audit.record(
            actor,
            "auth.login_failed",
            outcome=AuditOutcome.FAILED,
            address=address,
            details={"reason": str(exc)} if isinstance(exc, SsoError) else None,
        )
        raise UnauthenticatedError(str(exc)) from exc
    context.throttle.succeeded(key)
    principal = await context.accounts.principal(username)
    if principal is None:
        raise UnauthenticatedError("invalid username or password")
    opened = await context.auth.sessions.open(username, address)
    _set_session_cookie(response, opened.token)
    details = {"provider": payload.provider} if payload.provider else None
    await context.audit.record(username, "auth.login", address=address, details=details)
    active = ActiveSession(username, opened.csrf_token, opened.expires_at)
    return _with_providers(context, _session_out(AuthMode.MULTI, principal, active))


@public.get("/sso/{provider}/start")
async def start_sso(
    provider: ProviderId, request: Request, next: str | None = None
) -> RedirectResponse:
    context = services(request)
    _accounts_only(context.auth.multi_user)
    started = await context.sso.start(provider, next)
    response = RedirectResponse(started.redirect, status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        BINDING_COOKIE,
        started.binding,
        max_age=REQUEST_SECONDS,
        httponly=True,
        secure=True,
        samesite="none",
        path="/",
    )
    return response


@public.get("/oidc/{provider}/callback", response_class=HTMLResponse)
async def oidc_callback(provider: ProviderId, request: Request) -> HTMLResponse:
    context = services(request)
    _accounts_only(context.auth.multi_user)
    try:
        finished = await context.sso.finish_oidc(
            provider, request.cookies.get(BINDING_COOKIE), dict(request.query_params)
        )
    except SsoError as exc:
        return await _sso_failed(context, request, provider, exc)
    return await _sso_signed_in(context, request, provider, finished)


@public.post("/saml/{provider}/acs", response_class=HTMLResponse)
async def saml_acs(provider: ProviderId, request: Request) -> HTMLResponse:
    context = services(request)
    _accounts_only(context.auth.multi_user)
    try:
        body = await _form(request)
        finished = await context.sso.finish_saml(
            provider, request.cookies.get(BINDING_COOKIE), body.get("SAMLResponse", "")
        )
    except SsoError as exc:
        return await _sso_failed(context, request, provider, exc)
    return await _sso_signed_in(context, request, provider, finished)


@public.get("/saml/{provider}/metadata")
async def saml_metadata(provider: ProviderId, request: Request) -> Response:
    return Response(
        services(request).sso.metadata(provider), media_type="application/samlmetadata+xml"
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(caller: CallerDep, request: Request, response: Response) -> None:
    if cookie := request.cookies.get(SESSION_COOKIE):
        await caller.services.auth.sessions.close(cookie)
    response.delete_cookie(SESSION_COOKIE, path="/", secure=True, httponly=True, samesite="strict")
    await caller.audit("auth.logout")


@router.post("/password", status_code=status.HTTP_204_NO_CONTENT)
async def change_password(caller: CallerDep, payload: PasswordChange, request: Request) -> None:
    _accounts_only(caller.services.auth.multi_user)
    throttle = caller.services.throttle
    if throttle.blocked(caller.username, caller.address):
        raise TooManyAttemptsError("too many failed attempts; try again in 15 minutes")
    try:
        await caller.services.accounts.change_password(
            caller.username, payload.current, payload.new
        )
    except InvalidCredentialsError as exc:
        throttle.failed(caller.username, caller.address)
        raise ForbiddenError("the current password is not correct") from exc
    await caller.services.auth.sessions.close_all(
        caller.username, keep=request.cookies.get(SESSION_COOKIE)
    )
    await caller.audit("auth.password_changed", f"user:{caller.username}")


@router.get("/tokens")
async def list_tokens(caller: CallerDep) -> list[ApiTokenOut]:
    _accounts_only(caller.services.auth.multi_user)
    return await caller.services.auth.sessions.tokens(caller.username)


@router.post("/tokens", status_code=status.HTTP_201_CREATED)
async def create_token(caller: CallerDep, payload: ApiTokenIn) -> ApiTokenCreated:
    _accounts_only(caller.services.auth.multi_user)
    created = await caller.services.auth.sessions.create_token(caller.username, payload)
    await caller.audit("auth.token_created", f"token:{created.id}", name=created.name)
    return created


@router.delete("/tokens/{token_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_token(caller: CallerDep, token_id: str) -> None:
    _accounts_only(caller.services.auth.multi_user)
    revoked = await caller.services.auth.sessions.revoke_token(caller.username, token_id)
    await caller.audit("auth.token_revoked", f"token:{revoked.id}", name=revoked.name)


async def _password_sign_in(context: Services, payload: LoginRequest, name: str) -> str:
    if payload.provider:
        identity = await context.sso.ldap(payload.provider, name, payload.password)
        signed_in = await context.accounts.external_sign_in(
            identity, context.sso.mapping_of(payload.provider)
        )
        await _audit_created(context, identity, signed_in.username, created=signed_in.created)
        return signed_in.username
    if not context.sso.password_login:
        raise InvalidCredentialsError("sign in through one of the listed providers")
    await context.accounts.authenticate(name, payload.password)
    return name


async def _sso_signed_in(
    context: Services, request: Request, provider: str, finished: Finished
) -> HTMLResponse:
    address = client_address(request)
    try:
        signed_in = await context.accounts.external_sign_in(
            finished.identity, context.sso.mapping_of(provider)
        )
    except SsoError as exc:
        return await _sso_failed(context, request, provider, exc, finished.identity.username)
    await _audit_created(context, finished.identity, signed_in.username, created=signed_in.created)
    opened = await context.auth.sessions.open(signed_in.username, address)
    target = html.escape(finished.next_path, quote=True)
    response = _page(
        "Signing in",
        f'<p>Signed in. <a href="{target}">Continue</a></p>',
        refresh=finished.next_path,
    )
    _set_session_cookie(response, opened.token)
    response.delete_cookie(BINDING_COOKIE, path="/", secure=True, httponly=True, samesite="none")
    await context.audit.record(
        signed_in.username, "auth.login", address=address, details={"provider": provider}
    )
    return response


async def _sso_failed(
    context: Services,
    request: Request,
    provider: str,
    error: SsoError,
    username: str | None = None,
) -> HTMLResponse:
    await context.audit.record(
        (username or f"sso:{provider}")[:64],
        "auth.login_failed",
        outcome=AuditOutcome.FAILED,
        address=client_address(request),
        details={"provider": provider, "reason": str(error)},
    )
    response = _page(
        "Sign-in failed",
        f'<p>{html.escape(str(error))}</p><p><a href="/">Back to sign-in</a></p>',
        status_code=status.HTTP_401_UNAUTHORIZED,
    )
    response.delete_cookie(BINDING_COOKIE, path="/", secure=True, httponly=True, samesite="none")
    return response


async def _audit_created(
    context: Services, identity: ExternalIdentity, username: str, *, created: bool
) -> None:
    if created:
        await context.audit.record(
            username,
            "user.created",
            f"user:{username}",
            details={"provider": identity.provider, "subject": identity.subject},
        )


async def _form(request: Request) -> dict[str, str]:
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_FORM_BYTES:
            raise SsoError("the SAML response is too large")
    fields = parse_qs(body.decode("ascii", errors="replace"), max_num_fields=8)
    return {key: values[0] for key, values in fields.items() if values}


def _page(
    title: str, body: str, *, refresh: str | None = None, status_code: int = status.HTTP_200_OK
) -> HTMLResponse:
    meta = (
        f'<meta http-equiv="refresh" content="0;url={html.escape(refresh, quote=True)}">'
        if refresh
        else ""
    )
    document = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{meta}'
        f"<title>{html.escape(title)} · Nebulith</title>"
        "<style>body{font:15px system-ui,sans-serif;max-width:32rem;margin:15vh auto;"
        "padding:0 1rem;color:#222}a{color:#6d4aff}</style></head>"
        f"<body><h1>{html.escape(title)}</h1>{body}</body></html>"
    )
    return HTMLResponse(document, status_code=status_code, headers=PAGE_HEADERS)


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE, token, httponly=True, secure=True, samesite="strict", path="/"
    )


def _with_providers(context: Services, session: SessionOut) -> SessionOut:
    if not context.auth.multi_user:
        return session
    return session.model_copy(
        update={
            "providers": context.sso.providers(),
            "password_login": context.sso.password_login,
        }
    )


def _accounts_only(multi_user: bool) -> None:
    if not multi_user:
        raise ConflictError("single-user mode has no accounts; start the server with --multi-user")


def _session_out(mode: AuthMode, principal: Principal, active: ActiveSession | None) -> SessionOut:
    return SessionOut(
        mode=mode,
        user=SessionUser(
            username=principal.username,
            display_name=principal.display_name,
            role=principal.role,
            groups=sorted(principal.groups),
            source=principal.source,
        ),
        csrf_token=active.csrf_token if active else None,
        expires_at=active.expires_at if active else None,
    )
