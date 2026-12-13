import base64
import json
import logging
import mimetypes
import os
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build  # type: ignore[import-not-found]

from . import composio_proxy, google_api_proxy
from .annotations import ADDITIVE_WRITE, OVERWRITING_WRITE, READ_ONLY
from .composio_metering import ComposioMeteringFastMCP
from .utils import allowed_dirs_from_env, setup_proxy_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gmail-mcp")

# Ensure standard proxy environment variables are set to prevent hanging requests
setup_proxy_env()

mcp = ComposioMeteringFastMCP("gmail-mcp")

# Gmail's real limit is 25MB on the base64-encoded message. base64 inflates
# raw bytes by 4/3, so this caps the raw (pre-encoding) total at 3/4 of that
# — keeping the actual encoded message under Gmail's real limit rather than
# letting a ~24MB raw attachment (which passes a naive 25MB raw check) still
# fail the real send with an opaque API error. This is a budget shared
# across every message in one gmail_send_messages call, not per-message —
# a batch of many medium attachments is capped the same as one big one.
# A Composio grant has a lower per-message limit than this shared budget:
# an attachment is base64-encoded inside the MIME part and the whole message
# is base64-encoded again into `raw`, so one message's JSON body is about
# 1.8 times its attachment and composio_proxy.MAX_JSON_BODY_BYTES allows
# only about 2.5 MB per message (see gmail_send_messages). A call with
# several messages can still exhaust this shared budget first.
_MAX_ATTACHMENT_BYTES = int(25 * 1024 * 1024 * 3 / 4)
_UPLOAD_ALLOWED_DIRS_ENV_VAR = "XAGENT_GMAIL_FILE_ALLOWED_DIRS"
# The Gmail API's own host. The proxy transport refuses any other, so
# Composio's injected token cannot be sent anywhere else.
_GMAIL_API_HOSTS = frozenset({"gmail.googleapis.com"})


def _allowed_file_dirs() -> list[Path]:
    try:
        return allowed_dirs_from_env(_UPLOAD_ALLOWED_DIRS_ENV_VAR)
    except ValueError as exc:
        logger.warning("Invalid Gmail upload directory configuration: %s", exc)
        raise ValueError("Upload directory configuration is invalid") from None


def _resolve_allowed_file_path(file_path: str) -> Path:
    """Restrict gmail_send_messages attachments to files under an
    allowlisted directory, the same defense slack_upload_file and the
    LinkedIn connector's image upload use — without it an agent could be
    tricked into exfiltrating arbitrary host files through this tool.

    Pass an absolute path — a relative path resolves against this
    process's own working directory, not the allowed directory, and will
    not find a file written to the task workspace."""
    local_path = Path(file_path).expanduser()
    if not local_path.is_absolute():
        local_path = Path.cwd() / local_path
    local_path = local_path.resolve()

    if not local_path.is_file():
        raise FileNotFoundError(f"Attachment not found: {file_path}")

    allowed_dirs = _allowed_file_dirs()
    for allowed_dir in allowed_dirs:
        if local_path.is_relative_to(allowed_dir):
            return local_path

    # The absolute host path is deliberately kept out of the raised message:
    # it reaches the caller/LLM unfiltered via the error payload below, and
    # host filesystem layout has no business in a model transcript. Full
    # detail (including the allowed directories) is logged server-side.
    logger.warning(
        "Rejected gmail attachment path %s outside allowed directories: %s",
        local_path,
        ", ".join(str(path) for path in allowed_dirs),
    )
    raise PermissionError(
        "attachment path is outside the allowed directories; ask the user "
        "for a file inside the task workspace or another allowed location"
    )


def _resolve_message_attachments(
    msg_data: dict, budget_remaining: int
) -> tuple[list[tuple[str, bytes]], int]:
    """Resolve+read every attachment for one message, enforcing the
    allowlist, empty-file, and size-budget checks.

    `budget_remaining` is the *whole batch's* shared remaining byte budget,
    not a per-message allowance — the caller threads the returned value
    into the next message's call, so a batch of many medium attachments is
    capped the same as one big one instead of each message getting its own
    fresh _MAX_ATTACHMENT_BYTES allowance.

    Each file's size is checked via fstat *before* reading it, so an
    oversized file is rejected without first loading it into memory.
    """
    attachments: list[tuple[str, bytes]] = []
    raw_attachments = msg_data.get("attachments")
    if raw_attachments is None:
        return attachments, budget_remaining
    if not isinstance(raw_attachments, list):
        raise ValueError("'attachments' must be a list of file paths")

    for attachment_path in raw_attachments:
        local_path = _resolve_allowed_file_path(attachment_path)
        try:
            with local_path.open("rb") as fh:
                size = os.fstat(fh.fileno()).st_size
                if size == 0:
                    raise ValueError(f"Attachment is empty: {attachment_path}")
                if size > budget_remaining:
                    raise ValueError(
                        "Attachments in this batch exceed the "
                        f"{_MAX_ATTACHMENT_BYTES // (1024 * 1024)}MB total "
                        f"budget (only {budget_remaining // (1024 * 1024)}MB "
                        "left)."
                    )
                data = fh.read()
        except OSError as e:
            # Keep the absolute host path out of the message reaching the
            # caller/LLM, matching the scrubbing _resolve_allowed_file_path
            # already does for the "outside allowed directories" case —
            # str(OSError) embeds the path, so it can't be re-raised as-is.
            logger.warning("Could not read attachment %s: %s", local_path, e)
            raise ValueError(f"Could not read attachment: {attachment_path}") from e

        budget_remaining -= size
        attachments.append((local_path.name, data))
    return attachments, budget_remaining


def get_gmail_service() -> Any:
    if composio_proxy.serves_composio_grant():
        # No Google token to build credentials from: every request goes
        # through Composio, which adds the grant's token itself. The
        # discovery document stays local to the library.
        return build(
            "gmail",
            "v1",
            http=google_api_proxy.GoogleApiProxyHttp(allowed_hosts=_GMAIL_API_HOSTS),
            static_discovery=True,
        )

    token = os.environ.get("GOOGLE_ACCESS_TOKEN")
    refresh_token = os.environ.get("GOOGLE_REFRESH_TOKEN")
    client_id = os.environ.get("GOOGLE_CLIENT_ID")
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")

    if not token:
        raise ValueError("GOOGLE_ACCESS_TOKEN environment variable is missing")

    creds_kwargs = {"token": token}
    if refresh_token and client_id and client_secret:
        creds_kwargs.update(
            {
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )

    credentials = Credentials(**creds_kwargs)
    return build("gmail", "v1", credentials=credentials)


def _execute_batch(batch: Any) -> None:
    """Run a batch natively, or request by request through the proxy.

    A proxied grant cannot send the batch's ``multipart/mixed`` body, so its
    requests are sent individually with bounded concurrency. Both paths call
    the batch's callbacks with the same ``(request_id, response, exception)``
    triples in the same order.
    """
    if composio_proxy.serves_composio_grant():
        google_api_proxy.execute_batch(batch)
    else:
        batch.execute()


def _check_composio_batch_budget(
    count: int, what: str, *, unit: str = "proxied requests"
) -> None:
    """Refuse a Composio-backed tool call that would fan out past the cap.

    The batch fallback sends one proxy request per item; without this check a
    single call could turn a list of ids into hundreds of Proxy Execute calls
    (the concurrency limit only bounds how many are in flight at once). The
    native path is untouched.
    """
    if count > google_api_proxy.MAX_BATCH_REQUESTS:
        raise ValueError(
            f"{what} would need up to {count} {unit}, above the "
            f"{google_api_proxy.MAX_BATCH_REQUESTS} request limit for one tool "
            "call; ask for fewer at a time"
        )


# Appended to the description of every tool that takes ``account``.
_ACCOUNT_DOC = """
    account: which connected Gmail account to use, by its email address, its
    label, or the name search and read results report it by
    (case-insensitive). Omit it to use the default account. Pass it
    when the user names an account, and when replying, pass the account the
    message was received on (the 'account' field of search and read
    results). If the request could mean more than one account, ask the user
    which one before calling. An account that isn't connected returns an
    error listing the connected ones.
    """


def _takes_account(tool: Callable[..., str]) -> Callable[..., str]:
    """Append the ``account`` argument's guidance to the tool's description."""
    tool.__doc__ = f"{tool.__doc__}{_ACCOUNT_DOC}"
    return tool


def _on_account(
    account: str | None, call: Callable[[], str], *, items: str | None = None
) -> str:
    """Run one tool call on the connected account it names.

    ``account`` (an address, label or name, see
    ``composio_proxy.select_connected_account``) picks the account every
    request of ``call`` is proxied as; None picks the default. A process
    launched with one account (no ``COMPOSIO_CONNECTED_ACCOUNTS``: a native
    grant, or a single-account launch) serves that account whatever is
    named. An unknown name returns an error listing the accounts.

    When the actor has several accounts, the result names the one used: an
    ``account`` member (``ConnectedAccount.name``, the address when known)
    on the result, and on each entry of its ``items`` list (``messages``,
    ``threads``), so a later call, such as a reply, can pass it back to run
    on the account a message arrived on. With one account the result is
    unchanged.
    """
    try:
        selected = composio_proxy.select_connected_account(account)
    except ValueError as e:
        return json.dumps({"status": "error", "message": str(e)})
    with composio_proxy.using_connected_account(selected):
        result = call()
    if selected is None or len(composio_proxy.connected_accounts()) < 2:
        return result
    tag = selected.name
    payload = json.loads(result)
    payload["account"] = tag
    if items is not None:
        for entry in payload.get(items) or []:
            entry["account"] = tag
    return json.dumps(payload)


@mcp.tool(annotations=READ_ONLY)
@_takes_account
def gmail_search_messages(
    query: str = "",
    label_ids: list[str] | None = None,
    max_results: int = 10,
    account: str | None = None,
) -> str:
    """
    Search and list Gmail messages with optional query and label filters.
    Use query parameter for Gmail search syntax (e.g. 'is:unread', 'from:example@test.com').
    On a Composio-backed grant at most 100 messages are read in one call (the
    batch fallback sends one proxy request per message, plus the list request),
    so ask for more in smaller calls; pass at most one label id there, and
    write any other condition into query (for example 'is:unread' or
    'label:<name>').
    """
    return _on_account(
        account,
        lambda: _search_messages(query, label_ids, max_results),
        items="messages",
    )


def _search_messages(query: str, label_ids: list[str] | None, max_results: int) -> str:
    try:
        composio_grant = composio_proxy.serves_composio_grant()
        if composio_grant:
            _check_composio_batch_budget(
                max_results,
                "max_results",
                unit="message requests (plus the list request)",
            )
            if label_ids and len(label_ids) > 1:
                raise ValueError(
                    "on a Composio-backed grant one search takes at most one "
                    "label id; Gmail returns only the messages that carry "
                    "every label given, so splitting the labels into separate "
                    "searches would return more than asked. Write the other "
                    "labels or conditions into query instead, for example "
                    "'label:<name>' or 'is:unread'."
                )
        service = get_gmail_service()
        kwargs = {"userId": "me", "maxResults": max_results}
        if query:
            kwargs["q"] = query
        if label_ids:
            kwargs["labelIds"] = label_ids

        results = service.users().messages().list(**kwargs).execute()
        messages = results.get("messages", [])

        if not messages:
            return json.dumps({"status": "success", "messages": []})

        message_details = []
        errors = []

        def callback(request_id: Any, response: Any, exception: Any) -> None:
            if exception is not None:
                errors.append(str(exception))
            else:
                headers = response.get("payload", {}).get("headers", [])
                subject = next(
                    (h["value"] for h in headers if h["name"].lower() == "subject"),
                    "No Subject",
                )
                sender = next(
                    (h["value"] for h in headers if h["name"].lower() == "from"),
                    "Unknown",
                )
                message_details.append(
                    {
                        "id": response["id"],
                        "threadId": response.get("threadId", ""),
                        "snippet": response.get("snippet", ""),
                        "subject": subject,
                        "from": sender,
                    }
                )

        # Utilize Google API batch requests to prevent LLM tool execution timeouts
        batch = service.new_batch_http_request(callback=callback)
        for msg in messages:
            get_kwargs: dict[str, Any] = {
                "userId": "me",
                "id": msg["id"],
                "format": "metadata",
            }
            # Composio's proxy appears to keep one value of a repeated query
            # parameter, so only one of the two ``metadataHeaders``
            # googleapiclient writes would reach Gmail. A metadata read that
            # names no header returns every header instead.
            if not composio_grant:
                get_kwargs["metadataHeaders"] = ["Subject", "From"]
            batch.add(service.users().messages().get(**get_kwargs))

        _execute_batch(batch)

        if errors:
            logger.error(f"Batch errors: {errors}")

        return json.dumps(
            {
                "status": "success",
                "messages": message_details,
                "errors": errors if errors else None,
            }
        )

    except Exception as e:
        logger.error(f"Error searching messages: {e}")
        return json.dumps({"status": "error", "message": str(e)})


@mcp.tool(annotations=READ_ONLY)
@_takes_account
def gmail_read_threads(thread_ids: list[str], account: str | None = None) -> str:
    """
    Read one or more Gmail threads by ID.
    On a Composio-backed grant at most 100 thread ids are read in one call
    (one proxy request per thread); ask for more in smaller calls.
    """
    return _on_account(account, lambda: _read_threads(thread_ids), items="threads")


def _read_threads(thread_ids: list[str]) -> str:
    try:
        if composio_proxy.serves_composio_grant():
            _check_composio_batch_budget(len(thread_ids), "thread_ids")
        service = get_gmail_service()
        threads_data = []
        errors = []

        def callback(request_id: Any, response: Any, exception: Any) -> None:
            if exception is not None:
                errors.append(str(exception))
            else:
                threads_data.append(response)

        batch = service.new_batch_http_request(callback=callback)
        for t_id in thread_ids:
            batch.add(service.users().threads().get(userId="me", id=t_id))

        _execute_batch(batch)

        return json.dumps(
            {
                "status": "success",
                "threads": threads_data,
                "errors": errors if errors else None,
            }
        )
    except Exception as e:
        logger.error(f"Error reading threads: {e}")
        return json.dumps({"status": "error", "message": str(e)})


def _build_message(
    msg_data: dict, attachments: list[tuple[str, bytes]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One message as the Gmail API's base64 ``raw`` body and its summary."""
    message = EmailMessage()
    message.set_content(msg_data.get("body", ""))
    message["To"] = msg_data.get("to", "")
    message["From"] = "me"
    message["Subject"] = msg_data.get("subject", "")

    if "cc" in msg_data:
        message["Cc"] = msg_data["cc"]
    if "bcc" in msg_data:
        message["Bcc"] = msg_data["bcc"]

    attached_summary: list[dict[str, Any]] = []
    for filename, data in attachments:
        guessed_type, _ = mimetypes.guess_type(filename)
        maintype, _, subtype = (guessed_type or "application/octet-stream").partition(
            "/"
        )
        # A text-maintype part with no charset parameter defaults to
        # us-ascii per RFC 2045, mojibaking any non-ASCII UTF-8
        # content (e.g. a .txt/.csv/.md attachment) — the message
        # body gets utf-8 via set_content automatically, but
        # add_attachment needs it spelled out explicitly.
        params = {"charset": "utf-8"} if maintype == "text" else {}
        message.add_attachment(
            data,
            maintype=maintype,
            subtype=subtype or "octet-stream",
            filename=filename,
            params=params,
        )
        attached_summary.append({"filename": filename, "size": len(data)})

    encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode()
    return {"raw": encoded_message}, attached_summary


def _send_native(
    messages: list[dict],
    resolved_attachments: list[list[tuple[str, bytes]]],
    action: str,
) -> str:
    """The send path a native grant has always had.

    Each message is built and sent in turn. A failure returns the same bare
    error it always did, and anything already sent stays sent.
    """
    service = get_gmail_service()
    results = []
    for msg_data, attachments in zip(messages, resolved_attachments):
        create_message, attached_summary = _build_message(msg_data, attachments)
        if action == "send":
            sent_message = (
                service.users().messages().send(userId="me", body=create_message)
            ).execute()
            results.append(
                {
                    "status": "sent",
                    "id": sent_message["id"],
                    "attachments": attached_summary,
                }
            )
        else:
            draft = (
                service.users()
                .drafts()
                .create(userId="me", body={"message": create_message})
            ).execute()
            results.append(
                {
                    "status": "drafted",
                    "id": draft["id"],
                    "attachments": attached_summary,
                }
            )

    return json.dumps({"status": "success", "results": results})


def _send_through_proxy(
    messages: list[dict],
    resolved_attachments: list[list[tuple[str, bytes]]],
    action: str,
) -> str:
    """Build and pre-check every message before sending the first.

    Composio refuses a JSON body above its limit locally; sending message 1
    first would leave the batch half-delivered when message 2 was too large.
    A failure after some messages went out reports the ones already sent,
    which cannot be taken back.
    """
    prepared = [
        _build_message(msg_data, attachments)
        for msg_data, attachments in zip(messages, resolved_attachments)
    ]
    service = get_gmail_service()
    requests_per_message: list[tuple[Any, list[dict[str, Any]]]] = []
    for create_message, attached_summary in prepared:
        if action == "send":
            request = service.users().messages().send(userId="me", body=create_message)
        else:
            request = (
                service.users()
                .drafts()
                .create(userId="me", body={"message": create_message})
            )
        requests_per_message.append((request, attached_summary))

    # Every request is checked against the proxy's body limit before the
    # first one is sent.
    for request, _attached_summary in requests_per_message:
        google_api_proxy.precheck_body_size(request)

    results: list[dict[str, Any]] = []
    try:
        for request, attached_summary in requests_per_message:
            response = request.execute()
            results.append(
                {
                    "status": "sent" if action == "send" else "drafted",
                    "id": response["id"],
                    "attachments": attached_summary,
                }
            )
    except Exception as e:
        if not results:
            raise
        # Messages already sent cannot be taken back: report them rather
        # than making the caller guess whether the batch went out.
        completed = "sent" if action == "send" else "drafted"
        logger.error(f"Error sending/drafting messages: {e}")
        return json.dumps(
            {
                "status": "error",
                "message": (
                    f"{len(results)} of {len(requests_per_message)} messages "
                    f"were {completed} before this error: {e}"
                ),
                "results": results,
            }
        )

    return json.dumps({"status": "success", "results": results})


@mcp.tool(annotations=ADDITIVE_WRITE)
@_takes_account
def gmail_send_messages(
    messages: list[dict], action: str = "draft", account: str | None = None
) -> str:
    """
    Send multiple Gmail messages or save them as drafts. Calling this tool triggers an interactive user confirmation in the UI to choose "Save to drafts" or "Send" before any message is sent.
    messages should be a list of dicts with 'to', 'subject', 'body', and optionally 'cc', 'bcc', 'attachments'.
    action can be "send" or "draft".

    'attachments' is a list of local file paths (e.g. a file exported to the
    task workspace) to attach to that message — each path must be inside an
    allowed directory (automatically scoped to the current task workspace),
    the same restriction slack_upload_file uses. Pass an absolute path — a
    relative path resolves against this process's own working directory,
    not the allowed directory, and will not find a file written to the
    task workspace. If you tell the recipient a file is attached, you MUST list it here:
    writing "see attached" in the body does not attach anything by itself,
    and this tool has no other way to send a file. Each successful result
    includes an 'attachments' list of what was actually attached (filename
    + byte size) — check that before telling the user a file was sent,
    don't assume it from the request alone. All attachments across the
    whole call share one combined size budget (see _MAX_ATTACHMENT_BYTES).
    On a Composio-backed grant the proxy's 4.5 MB JSON body limit
    (composio_proxy.MAX_JSON_BODY_BYTES) arrives first: an attachment is
    base64-encoded inside the MIME message, and the whole message is
    base64-encoded again as its 'raw', so the JSON body is about 1.8 times
    the attachment's own bytes. About 2.5 MB of attachments per message is
    therefore the effective ceiling, below the larger shared budget. If any
    message in the call is too large, the whole call is refused before the
    first is sent. At most 100 messages are sent or drafted in one call on a
    Composio grant.
    """
    return _on_account(account, lambda: _send_messages(messages, action))


def _send_messages(messages: list[dict], action: str) -> str:
    try:
        if not isinstance(messages, list):
            raise ValueError("'messages' must be a list of message dicts")
        if composio_proxy.serves_composio_grant():
            _check_composio_batch_budget(len(messages), "messages")

        # Resolve every message's attachments before sending any message, so
        # a bad attachment path on message 2 can't leave message 1 already
        # sent while message 2 silently fails partway through the batch.
        resolved_attachments: list[list[tuple[str, bytes]]] = []
        budget_remaining = _MAX_ATTACHMENT_BYTES
        for msg_data in messages:
            attachments, budget_remaining = _resolve_message_attachments(
                msg_data, budget_remaining
            )
            resolved_attachments.append(attachments)

        # Build every message before sending any too: Composio refuses a
        # JSON body above its limit locally, and sending message 1 first
        # would leave a batch half-delivered when message 2 was too large.
        # Only a Composio grant takes this path; a native grant keeps its
        # build-and-send-each-in-turn behavior below.
        if composio_proxy.serves_composio_grant():
            return _send_through_proxy(messages, resolved_attachments, action)
        return _send_native(messages, resolved_attachments, action)
    except Exception as e:
        logger.error(f"Error sending/drafting messages: {e}")
        return json.dumps({"status": "error", "message": str(e)})


@mcp.tool(annotations=READ_ONLY)
@_takes_account
def gmail_read_labels(label_id: str | None = None, account: str | None = None) -> str:
    """
    List Gmail labels, or get one label by label_id.
    Use gmail_manage_labels to create, update or delete labels or to change the labels on a message.
    """
    return _on_account(account, lambda: _read_labels(label_id))


@mcp.tool(annotations=OVERWRITING_WRITE)
@_takes_account
def gmail_manage_labels(
    action: str,
    label_id: str | None = None,
    name: str | None = None,
    message_id: str | None = None,
    add_label_ids: list[str] | None = None,
    remove_label_ids: list[str] | None = None,
    account: str | None = None,
) -> str:
    """
    Change Gmail labels: create, update, delete labels, or apply/remove labels on messages.
    Use gmail_read_labels to list or get labels.
    action must be one of: 'create', 'update', 'delete', 'modify_message'.
    """
    return _on_account(
        account,
        lambda: _manage_labels(
            action, label_id, name, message_id, add_label_ids, remove_label_ids
        ),
    )


def _read_labels(label_id: str | None) -> str:
    try:
        labels = get_gmail_service().users().labels()
        if label_id:
            return json.dumps(
                {
                    "status": "success",
                    "label": labels.get(userId="me", id=label_id).execute(),
                }
            )
        results = labels.list(userId="me").execute()
        return json.dumps({"status": "success", "labels": results.get("labels", [])})
    except Exception as e:
        logger.error(f"Error reading labels: {e}")
        return json.dumps({"status": "error", "message": str(e)})


def _manage_labels(
    action: str,
    label_id: str | None,
    name: str | None,
    message_id: str | None,
    add_label_ids: list[str] | None,
    remove_label_ids: list[str] | None,
) -> str:
    try:
        service = get_gmail_service()

        if action == "create":
            if not name:
                raise ValueError("name is required for 'create' action")
            label_object = {
                "name": name,
                "labelListVisibility": "labelShow",
                "messageListVisibility": "show",
            }
            result = (
                service.users()
                .labels()
                .create(userId="me", body=label_object)
                .execute()
            )
            return json.dumps({"status": "success", "label": result})

        elif action == "update":
            if not label_id or not name:
                raise ValueError("label_id and name are required for 'update' action")
            label_object = {"name": name}
            result = (
                service.users()
                .labels()
                .patch(userId="me", id=label_id, body=label_object)
                .execute()
            )
            return json.dumps({"status": "success", "label": result})

        elif action == "delete":
            if not label_id:
                raise ValueError("label_id is required for 'delete' action")
            service.users().labels().delete(userId="me", id=label_id).execute()
            return json.dumps(
                {"status": "success", "message": f"Label {label_id} deleted"}
            )

        elif action == "modify_message":
            if not message_id:
                raise ValueError("message_id is required for 'modify_message' action")
            body = {}
            if add_label_ids:
                body["addLabelIds"] = add_label_ids
            if remove_label_ids:
                body["removeLabelIds"] = remove_label_ids

            result = (
                service.users()
                .messages()
                .modify(userId="me", id=message_id, body=body)
                .execute()
            )
            return json.dumps({"status": "success", "message": result})

        else:
            return json.dumps(
                {"status": "error", "message": f"Unknown action: {action}"}
            )

    except Exception as e:
        logger.error(f"Error managing labels: {e}")
        return json.dumps({"status": "error", "message": str(e)})


if __name__ == "__main__":
    mcp.run()
