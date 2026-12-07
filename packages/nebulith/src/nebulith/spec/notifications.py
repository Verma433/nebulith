from enum import StrEnum
from typing import Annotated

from pydantic import StringConstraints

from nebulith.spec._base import SpecModel, param

EMAIL_PATTERN = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}$"
MAX_RECIPIENTS = 10

EmailAddress = Annotated[str, StringConstraints(pattern=EMAIL_PATTERN, max_length=254)]


class NotifyOn(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Notifications(SpecModel):
    email: list[EmailAddress] = param(
        default_factory=list[str],
        description="Addresses the server e-mails when the run ends. Needs SMTP on the server.",
        max_length=MAX_RECIPIENTS,
    )
    on: list[NotifyOn] = param(
        default_factory=lambda: [NotifyOn.SUCCEEDED, NotifyOn.FAILED],
        description="Outcomes that send a notification.",
        min_length=1,
    )
