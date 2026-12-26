import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const apiRequestMock = vi.hoisted(() => vi.fn());

vi.mock("@/lib/utils", async () => {
  const actual = await vi.importActual<typeof import("@/lib/utils")>("@/lib/utils");
  return { ...actual, getApiUrl: () => "http://api.local" };
});

vi.mock("@/lib/api-wrapper", () => ({
  apiRequest: apiRequestMock,
}));

import { openBuiltinOAuthPopup, openMcpOAuthPopup, openMcpServerOAuthPopup } from "./oauth-connect";
import { MCP_OAUTH_POPUP_WINDOW_NAME } from "@/lib/mcp-utils";

function fakePopup(overrides: Partial<Window> = {}): Window {
  return { closed: false, close: vi.fn(), location: { replace: vi.fn() }, ...overrides } as unknown as Window;
}

function fakeMcpPopup(overrides: Partial<Window> = {}): Window {
  return {
    closed: false,
    close: vi.fn(),
    opener: null,
    location: { href: "" },
    ...overrides,
  } as unknown as Window;
}

function jsonResponse(data: unknown, init?: ResponseInit) {
  return new Response(JSON.stringify(data), {
    status: 200,
    headers: { "Content-Type": "application/json" },
    ...init,
  });
}

describe("openBuiltinOAuthPopup", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    apiRequestMock.mockReset().mockImplementation(async (url: string) => jsonResponse({ authorization_url: `${new URL(url).pathname}?ticket=short-proof`, callback_origin: "http://callback.local" }));
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("opens blank synchronously and POSTs app id and redirect without a query JWT", async () => {
    const popup = fakePopup();
    const windowOpenSpy = vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);

    expect(windowOpenSpy).toHaveBeenCalledTimes(1);
    const [url] = windowOpenSpy.mock.calls[0];
    expect(url).toBe("about:blank");
    expect(apiRequestMock).toHaveBeenCalledWith("http://api.local/api/auth/google/login", expect.objectContaining({
      method: "POST", credentials: "include",
      body: JSON.stringify({ app_id: "gmail", redirect: window.location.origin }),
    }));

    // Settle via close, not leaving the poll timer/message listener dangling
    // for the rest of the file to (silently) inherit.
    (popup as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await pending;
  });

  it("omits app_id from the POST body for the bare batch-connect login", async () => {
    const popup = fakePopup();
    const windowOpenSpy = vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google" });
    await vi.advanceTimersByTimeAsync(0);

    const [url] = windowOpenSpy.mock.calls[0];
    expect(url).toBe("about:blank");
    expect(JSON.parse(apiRequestMock.mock.calls[0][1].body)).toEqual({ redirect: window.location.origin });

    (popup as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await pending;
  });

  it("resolves success:false immediately when the popup is blocked", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);

    const result = await openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });

    expect(result).toEqual({ success: false, popupBlocked: true });
  });

  it("resolves success:true on an oauth-success postMessage for this call's own provider/app_id, and ignores unrelated messages", async () => {
    const popup = fakePopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);

    window.dispatchEvent(new MessageEvent("message", { data: { type: "something-else" } }));
    window.dispatchEvent(
      new MessageEvent("message", { source: popup, origin: "http://callback.local", data: { type: "oauth-success", provider: "gmail" } })
    );

    await expect(pending).resolves.toEqual({ success: true });
  });

  it("closes its own popup once it resolves, so a stale window can't swallow a later completion", async () => {
    const popup = fakePopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);
    window.dispatchEvent(
      new MessageEvent("message", { source: popup, origin: "http://callback.local", data: { type: "oauth-success", provider: "gmail" } })
    );
    await pending;

    expect(popup.close).toHaveBeenCalledTimes(1);
  });

  it("keeps the app id in JSON and never serializes the caller's token into a URL or body", async () => {
    const popup = fakePopup();
    const windowOpenSpy = vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "app id/weird" });
    await vi.advanceTimersByTimeAsync(0);

    const [url] = windowOpenSpy.mock.calls[0];
    expect(url).toBe("about:blank");
    expect(JSON.parse(apiRequestMock.mock.calls[0][1].body).app_id).toBe("app id/weird");
    expect(JSON.stringify(apiRequestMock.mock.calls)).not.toContain("tok en");

    (popup as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await pending;
  });

  it("does not resolve a call for one provider when a concurrent call's popup for a different provider/app finishes first", async () => {
    // connect-apps-field.tsx's connectingKeys allows more than one of these
    // open at once (e.g. HubSpot and Gmail both in flight); each call's own
    // window "message" listener must ignore a sibling's success postMessage.
    const gmailPopup = fakePopup();
    vi.spyOn(window, "open")
      .mockReturnValueOnce(fakePopup())
      .mockReturnValueOnce(gmailPopup);

    const hubspotPending = openBuiltinOAuthPopup({ provider: "hubspot" });
    const gmailPending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);

    // Gmail's popup finishes first - must resolve only the gmail call.
    window.dispatchEvent(
      new MessageEvent("message", { source: gmailPopup, origin: "http://callback.local", data: { type: "oauth-success", provider: "gmail" } })
    );
    await expect(gmailPending).resolves.toEqual({ success: true });

    await vi.advanceTimersByTimeAsync(5 * 60 * 1000);
    await expect(hubspotPending).resolves.toEqual({ success: false });
  });

  it("resolves success:false once the popup is closed without a success message", async () => {
    const popup = fakePopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);

    (popup as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);

    await expect(pending).resolves.toEqual({ success: false });
  });

  it("resolves success:false after the timeout even if the popup never closes", async () => {
    vi.spyOn(window, "open").mockReturnValue(fakePopup());

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);

    await vi.advanceTimersByTimeAsync(5 * 60 * 1000);

    await expect(pending).resolves.toEqual({ success: false });
  });

  it("stops listening after resolving, so a late success message is a no-op", async () => {
    const popup = fakePopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    const removeEventListenerSpy = vi.spyOn(window, "removeEventListener");

    const pending = openBuiltinOAuthPopup({ provider: "google", appId: "gmail" });
    await vi.advanceTimersByTimeAsync(0);
    window.dispatchEvent(
      new MessageEvent("message", { source: popup, origin: "http://callback.local", data: { type: "oauth-success", provider: "gmail" } })
    );
    await pending;

    expect(removeEventListenerSpy).toHaveBeenCalledWith("message", expect.any(Function));
  });
});

describe("openMcpOAuthPopup", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    apiRequestMock.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("resolves connected:false and popupBlocked when window.open returns null", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);

    const result = await openMcpOAuthPopup({ appId: "granola" });

    expect(result).toEqual({ connected: false, popupBlocked: true });
    expect(apiRequestMock).not.toHaveBeenCalled();
  });

  it("opens about:blank first, POSTs the connect endpoint, then navigates the popup to the authorization url", async () => {
    const popup = fakeMcpPopup();
    const windowOpenSpy = vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(
      jsonResponse({ authorization_url: "https://mcp.granola.ai/authorize?x=1" })
    );
    apiRequestMock.mockResolvedValueOnce(jsonResponse([{ id: "granola", is_connected: true }]));

    const pending = openMcpOAuthPopup({ appId: "granola" });

    expect(windowOpenSpy).toHaveBeenCalledWith(
      "about:blank",
      MCP_OAUTH_POPUP_WINDOW_NAME,
      expect.stringContaining("width=600")
    );

    await vi.waitFor(() => {
      expect((popup as unknown as { location: { href: string } }).location.href).toBe(
        "https://mcp.granola.ai/authorize?x=1"
      );
    });
    expect(apiRequestMock).toHaveBeenNthCalledWith(
      1,
      "http://api.local/api/mcp/apps/granola/oauth/connect",
      expect.objectContaining({
        method: "POST",
        // Without this, connect_mcp_oauth's Accept-based content negotiation
        // (src/xagent/web/api/mcp.py) returns a redirect instead of
        // {authorization_url} JSON, and every mcp_oauth connect fails.
        headers: expect.objectContaining({ Accept: "application/json", "X-XAgent-OAuth-Launch-Version": "2" }),
        body: JSON.stringify({ redirect_after: "/tools?tab=mcp" }),
      })
    );

    (popup as unknown as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);

    await expect(pending).resolves.toEqual({ connected: true });
    expect(apiRequestMock).toHaveBeenNthCalledWith(2, "http://api.local/api/mcp/apps?location=remote");
  });

  it("negotiates regional bootstrap and navigates only after same-origin configuration validation", async () => {
    const popup = fakeMcpPopup({ opener: {} as Window });
    vi.spyOn(window, "open").mockReturnValue(popup);
    const authorizationUrl = "https://cloud.xagent.co/api/oauth/launch/au?ticket=proof";
    apiRequestMock.mockResolvedValueOnce(jsonResponse({
      authorization_url: authorizationUrl,
      launch_mode: "regional_bootstrap",
    }));
    apiRequestMock.mockResolvedValueOnce(jsonResponse([{ id: "granola", is_connected: true }]));
    let releaseConfig!: (response: Response) => void;
    const fetchConfig = vi.fn().mockReturnValue(new Promise<Response>((resolve) => { releaseConfig = resolve; }));
    vi.stubGlobal("fetch", fetchConfig);

    const pending = openMcpOAuthPopup({ appId: "granola" });
    await vi.waitFor(() => expect(fetchConfig).toHaveBeenCalledWith("/api/deployment-config", {
      credentials: "same-origin", cache: "no-store", redirect: "error",
    }));
    expect(apiRequestMock).toHaveBeenNthCalledWith(1,
      "http://api.local/api/mcp/apps/granola/oauth/connect",
      expect.objectContaining({ headers: expect.objectContaining({ "X-XAgent-OAuth-Launch-Version": "2" }) }));
    expect(popup.opener).toBeNull();
    expect(popup.location.href).toBe("");
    releaseConfig(jsonResponse({ oauth_authorization_origins: ["https://cloud.xagent.co"] }));
    await vi.waitFor(() => expect(popup.location.href).toBe(authorizationUrl));
    (popup as unknown as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await expect(pending).resolves.toEqual({ connected: true });
    expect(apiRequestMock).toHaveBeenNthCalledWith(2, "http://api.local/api/mcp/apps?location=remote");
  });

  it.each([
    "https://evil.example/api/oauth/launch/au?ticket=proof",
    "https://cloud.xagent.co/api/oauth/launch/au?ticket=proof&ticket=duplicate",
    "https://cloud.xagent.co/api/auth/google/login?ticket=proof",
  ])("rejects an invalid negotiated bootstrap destination without navigating: %s", async (authorizationUrl) => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({
      authorization_url: authorizationUrl, launch_mode: "regional_bootstrap",
    }));
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({
      oauth_authorization_origins: ["https://cloud.xagent.co"],
    })));

    await expect(openMcpOAuthPopup({ appId: "granola" })).resolves.toEqual({ connected: false });
    expect(popup.location.href).toBe("");
    expect(popup.close).toHaveBeenCalledOnce();
    expect(apiRequestMock).toHaveBeenCalledOnce();
  });

  it("resolves connected:false with the backend's own error detail, without ever opening the popup's location, when the connect POST fails", async () => {
    const popup = fakeMcpPopup();
    const closeSpy = vi.fn();
    vi.spyOn(window, "open").mockReturnValue({ ...popup, close: closeSpy } as unknown as Window);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({ detail: "no" }, { status: 500 }));

    const result = await openMcpOAuthPopup({ appId: "granola" });

    expect(result).toEqual({ connected: false, message: "no" });
    expect(closeSpy).toHaveBeenCalledTimes(1);
  });

  it("omits message when the connect POST fails with a body that carries no readable detail", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue({ ...popup, close: vi.fn() } as unknown as Window);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({}, { status: 500 }));

    const result = await openMcpOAuthPopup({ appId: "granola" });

    expect(result).toEqual({ connected: false });
  });

  it("encodes the app id in the connect route, since it is interpolated into a URL path segment", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({}, { status: 500 }));

    await openMcpOAuthPopup({ appId: "weird/app?id" });

    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/mcp/apps/weird%2Fapp%3Fid/oauth/connect",
      expect.anything()
    );
  });

  it("closes the popup on timeout when the user never closes it themselves", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(
      jsonResponse({ authorization_url: "https://mcp.granola.ai/authorize" })
    );
    apiRequestMock.mockResolvedValueOnce(jsonResponse([{ id: "granola", is_connected: false }]));

    const pending = openMcpOAuthPopup({ appId: "granola" });
    await vi.waitFor(() => expect(apiRequestMock).toHaveBeenCalledTimes(1));

    await vi.advanceTimersByTimeAsync(5 * 60 * 1000);
    await pending;

    expect(popup.close).toHaveBeenCalledTimes(1);
  });

  it("resolves connected:false when the popup closes but the app is still not connected on recheck", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(
      jsonResponse({ authorization_url: "https://mcp.granola.ai/authorize" })
    );
    apiRequestMock.mockResolvedValueOnce(jsonResponse([{ id: "granola", is_connected: false }]));

    const pending = openMcpOAuthPopup({ appId: "granola" });
    await vi.waitFor(() => expect(apiRequestMock).toHaveBeenCalledTimes(1));

    (popup as unknown as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);

    await expect(pending).resolves.toEqual({ connected: false });
  });
});

describe("openMcpServerOAuthPopup", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    apiRequestMock.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("resolves popupBlocked without preparing anything when window.open returns null", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    const prepare = vi.fn();

    await expect(openMcpServerOAuthPopup({ prepare })).resolves.toEqual({ started: false, popupBlocked: true });

    expect(prepare).not.toHaveBeenCalled();
    expect(apiRequestMock).not.toHaveBeenCalled();
  });

  it("opens the popup before preparing, then connects the prepared server and waits for the popup to close", async () => {
    const popup = fakeMcpPopup();
    const windowOpenSpy = vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({ authorization_url: "https://mcp.acme.test/authorize?x=1" }));
    const order: string[] = [];
    windowOpenSpy.mockImplementation(() => {
      order.push("open");
      return popup;
    });
    const prepare = vi.fn(async () => {
      order.push("prepare");
      return { serverId: 7 };
    });

    const pending = openMcpServerOAuthPopup({ prepare });
    await vi.waitFor(() => {
      expect((popup as unknown as { location: { href: string } }).location.href).toBe(
        "https://mcp.acme.test/authorize?x=1"
      );
    });

    expect(order).toEqual(["open", "prepare"]);
    expect(apiRequestMock).toHaveBeenCalledWith(
      "http://api.local/api/mcp/7/oauth/connect",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ Accept: "application/json", "X-XAgent-OAuth-Launch-Version": "2" }),
        body: JSON.stringify({ redirect_after: "/tools?tab=mcp" }),
      })
    );
    let settled = false;
    void pending.then(() => { settled = true; });
    await vi.advanceTimersByTimeAsync(1000);
    expect(settled).toBe(false);

    (popup as unknown as { closed: boolean }).closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await expect(pending).resolves.toEqual({ started: true, serverId: 7 });
  });

  it("closes the popup and starts nothing when there is no server to connect", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    await expect(openMcpServerOAuthPopup({ prepare: async () => ({ rejected: "unsupported" }) })).resolves.toEqual({
      started: false,
      rejected: "unsupported",
    });

    expect(popup.close).toHaveBeenCalledTimes(1);
    expect(apiRequestMock).not.toHaveBeenCalled();
  });

  it("closes the popup and starts nothing when preparing throws", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    await expect(
      openMcpServerOAuthPopup({ prepare: async () => { throw new Error("boom"); } })
    ).resolves.toEqual({ started: false });

    expect(popup.close).toHaveBeenCalledTimes(1);
  });

  it("answers the backend's own reason, with the popup closed, when the connect POST fails", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(
      jsonResponse({ detail: { code: "rate_limited", message: "Slow down" } }, { status: 429 })
    );

    const result = await openMcpServerOAuthPopup({ prepare: async () => ({ serverId: 7 }) });

    expect(result.started).toBe(false);
    expect(result.message).toBe("Slow down");
    expect(popup.close).toHaveBeenCalledTimes(1);
    expect((popup as unknown as { location: { href: string } }).location.href).toBe("");
  });

  it("closes the popup on timeout when the user never closes it", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);
    apiRequestMock.mockResolvedValueOnce(jsonResponse({ authorization_url: "https://mcp.acme.test/authorize" }));

    const pending = openMcpServerOAuthPopup({ prepare: async () => ({ serverId: 7 }) });
    await vi.waitFor(() => expect(apiRequestMock).toHaveBeenCalledTimes(1));
    await vi.advanceTimersByTimeAsync(5 * 60 * 1000);

    await expect(pending).resolves.toEqual({ started: true, serverId: 7 });
    expect(popup.close).toHaveBeenCalledTimes(1);
  });

  it("closes the popup and sends no connect POST when the caller has moved on while preparing", async () => {
    const popup = fakeMcpPopup();
    vi.spyOn(window, "open").mockReturnValue(popup);

    const result = await openMcpServerOAuthPopup({ prepare: async () => ({ serverId: 7 }), isCurrent: () => false });

    expect(result.started).toBe(false);
    expect(popup.close).toHaveBeenCalledTimes(1);
    expect(apiRequestMock).not.toHaveBeenCalled();
  });
});
