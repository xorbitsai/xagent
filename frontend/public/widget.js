(function () {
  // Config
  var scriptTag = document.currentScript;
  var host = new URL(scriptTag.src).origin;

  // Host-page API: window.XagentWidget.open(options), close() and isOpen(),
  // plus OPEN_CHANGE_EVENT on window. Every warning carries a fixed text plus,
  // at most, the host page's own option names.
  var W_NO_INSTANCE = 'Xagent Widget: XagentWidget.open() was called, but no chat widget is active on this page.';
  var W_NO_INSTANCE_CLOSE = 'Xagent Widget: XagentWidget.close() was called, but no chat widget is active on this page.';
  var W_OLD_INSTANCE_CLOSE = 'Xagent Widget: XagentWidget.close() was called, but the newest chat widget on this page comes from an older widget.js that does not support it.';
  var W_BAD_OPTIONS = 'Xagent Widget: XagentWidget.open() expects an options object; opening the chat without sending a message.';
  var W_UNKNOWN_OPTIONS_PREFIX = 'Xagent Widget: XagentWidget.open() ignored unknown option(s): ';
  var W_BAD_EXPANDED = 'Xagent Widget: XagentWidget.open() expanded must be true or false; ignoring it.';
  var W_BAD_CONTINUE = 'Xagent Widget: XagentWidget.open() continueConversation must be true or false; ignoring it.';
  // Dispatched on window each time a panel opens or closes, with detail.open
  // set to its new state, so a page that opens the chat from its own control
  // can keep that control in step. Every widget on the page sends it, while
  // close() and isOpen() act on the newest one only, so the two agree on a
  // page with a single widget. The event is sent once the open or close has
  // finished, including the message delivery of open(), and detail.open is
  // the state when that event was sent. A listener that itself calls open() or
  // close() sends a nested event, which listeners registered after it receive
  // before the outer one, so a page should read XagentWidget.isOpen() for the
  // current state rather than rely on the order of events.
  var OPEN_CHANGE_EVENT = 'xagentwidget:openchange';

  // Shared by every widget.js instance on the page: the API targets the newest
  // instance that is still live, and falls back to an older one once the newer
  // one is torn down. Defined before this instance can fail to initialize, so a
  // host page always gets a callable object and a console warning instead of a
  // TypeError. Each instance assigns equivalent functions that read only this
  // shared list, so whichever instance assigned them last makes no difference,
  // except that a copy of an older widget.js assigns open() alone.
  function xagentOpenTargets() {
    if (!Array.isArray(window.__xagentWidgetOpenTargets)) {
      window.__xagentWidgetOpenTargets = [];
    }
    return window.__xagentWidgetOpenTargets;
  }
  // The list also holds entries from other copies of this script on the page,
  // which may be older and lack close or isOpen: callers check before calling.
  function newestLiveTarget() {
    var targets = xagentOpenTargets();
    for (var i = targets.length - 1; i >= 0; i--) {
      if (targets[i].isLive()) return targets[i];
    }
    return null;
  }
  window.XagentWidget = {
    open: function (options) {
      var target = newestLiveTarget();
      if (target) {
        target.open(options);
      } else {
        console.warn(W_NO_INSTANCE);
      }
      return undefined;
    },
    close: function () {
      var target = newestLiveTarget();
      if (target && typeof target.close === 'function') {
        target.close();
      } else if (target) {
        // An older widget.js has no close(); acting on an older target
        // instead would close a widget that is not the newest one.
        console.warn(W_OLD_INSTANCE_CLOSE);
      } else {
        console.warn(W_NO_INSTANCE_CLOSE);
      }
      return undefined;
    },
    isOpen: function () {
      var target = newestLiveTarget();
      return !!target && typeof target.isOpen === 'function' && target.isOpen() === true;
    }
  };

  var SESSION_TIMEOUT_MS = 5000;          // constants appendix #16
  // Transport failures (a rejected fetch, a timed-out attempt, an uncoded 5xx)
  // are retried without a limit, so a widget left open across a backend
  // restart recovers instead of ending in a terminal state. The delay grows by
  // 1.5x from one second to a five-minute cap with +/-20% jitter, the same
  // back-off as the chat page's WebSocket (use-websocket reconnectDelayMs).
  // Retrying past the server's 30 s idempotency window is safe: an attempt
  // that never reached the server is simply served, and one that did gets a
  // final verdict (grant_already_used, reconnect_invalid) rather than a
  // second session. The exception is an attempt that may have reached a live
  // server without its answer reaching us -- one that timed out, or a 504: the
  // next attempt then waits at most maxDelayAfterTimeoutMs, so that 5 s
  // timeout + wait + 5 s request stays inside the window and can still replay
  // the answer. Known error codes stay final; rate limits keep their own small
  // budget.
  var SESSION_RETRY_POLICY = {
    maxRateLimitRetries: 2,
    maxRateLimitWaitMs: 30000,
    baseDelayMs: 1000,
    backoffFactor: 1.5,
    maxDelayMs: 300000,
    maxDelayAfterTimeoutMs: 10000,
    jitter: 0.2,
    // Extra random wait, as a fraction of the wait, added after a 429 or 503
    // so that clients refused together do not come back together. At most
    // +50% of a wait of at most 30 s is 45 s, under the 60 s staleness threshold and far
    // under the 10 min reconnect token replay window.
    spread: 0.5,
    // After this many transport retries, a rejected fetch logs the CSP/CORS hint.
    unreachableHintAfter: 5
  };
  var SESSION_RETRY_AFTER_FALLBACK_MS = 1000;
  var SESSION_REFRESH_THRESHOLD_MS = 60000;
  // How long a Session connection must stay open before rapidRecoveries resets.
  // beginStability only times this from session_connection_open; it never
  // looks at frames. Once the Session server confirms heartbeats, the iframe
  // declares a connection dead after 30 s without a frame (use-websocket
  // DEAD_AFTER_MS), so staying open for twice that span implies frames arrived.
  // Until the server confirms heartbeats, the trade-off is that a link dropping
  // 15-60 s after opening, which a 15 s window would treat as stable, also
  // counts toward the rapid-recovery breaker.
  var SESSION_STABLE_CONNECTION_MS = 60000;
  var SESSION_ERROR_CODES = {
    grant_malformed: true,
    signature_invalid: true,
    grant_expired: true,
    grant_already_used: true,
    agent_not_granted: true,
    agent_not_available: true,
    widget_disabled: true,
    invalid_input: true,
    invalid_runtime_context: true,
    encryption_required: true,
    reconnect_invalid: true,
    session_expired: true,
    identity_mismatch: true,
    rate_limited: true
  };
  // Only diagnostic reasons registered for their session error code may be logged.
  var SESSION_ERROR_REASONS = {
    agent_not_granted: {
      origin_not_allowed: true
    }
  };
  function sessionAbortError() {
    return new DOMException('session request superseded', 'AbortError');
  }

  // A wake cuts every subscribed delay short, e.g. when the page becomes
  // visible again or the network comes back.
  function createSessionWake() {
    var waiters = [];
    return {
      subscribe: function (callback) {
        waiters.push(callback);
        return function () {
          var index = waiters.indexOf(callback);
          if (index !== -1) waiters.splice(index, 1);
        };
      },
      fire: function () {
        var current = waiters;
        waiters = [];
        current.forEach(function (callback) { callback(); });
      }
    };
  }

  function sessionDelay(ms, signal, wake) {
    return new Promise(function (resolve, reject) {
      if (signal.aborted) {
        reject(sessionAbortError());
        return;
      }
      var unsubscribe = wake ? wake.subscribe(finish) : null;
      var timer = setTimeout(finish, ms);
      function cleanup() {
        clearTimeout(timer);
        signal.removeEventListener('abort', onAbort);
        if (unsubscribe) unsubscribe();
      }
      function finish() {
        cleanup();
        resolve();
      }
      function onAbort() {
        cleanup();
        reject(sessionAbortError());
      }
      signal.addEventListener('abort', onAbort, { once: true });
    });
  }

  // `attempt` is 1-based; `random` is a value in [0, 1). Whole milliseconds.
  function sessionRetryDelayMs(policy, attempt, random) {
    var nominal = Math.min(
      policy.maxDelayMs,
      policy.baseDelayMs * Math.pow(policy.backoffFactor, Math.max(0, attempt - 1))
    );
    return Math.round(nominal * (1 - policy.jitter + 2 * policy.jitter * random));
  }

  // Adds a random share of up to policy.spread of `waitMs` (at least of the
  // one-second fallback, so a Retry-After of 0 still spreads), in whole
  // milliseconds. `random` is a value in [0, 1).
  function sessionSpreadDelayMs(policy, waitMs, random) {
    var base = Math.max(waitMs, SESSION_RETRY_AFTER_FALLBACK_MS);
    return waitMs + Math.floor(base * policy.spread * random);
  }

  function isPlainSessionErrorObject(value) {
    if (!value || typeof value !== 'object') return false;
    // Prototype identity is not affected by host-page Symbol.toStringTag pollution.
    var prototype = Object.getPrototypeOf(value);
    return prototype === Object.prototype;
  }

  function ownSessionErrorString(value, key) {
    if (!Object.prototype.hasOwnProperty.call(value, key)) return null;
    var candidate = value[key];
    return typeof candidate === 'string' ? candidate : null;
  }

  function sessionErrorEnvelope(result) {
    if (!isPlainSessionErrorObject(result.data) ||
        !Object.prototype.hasOwnProperty.call(result.data, 'error') ||
        !isPlainSessionErrorObject(result.data.error)) {
      return { code: null, reason: null };
    }
    var error = result.data.error;
    var code = ownSessionErrorString(error, 'code');
    var reason = ownSessionErrorString(error, 'reason');
    var allowedReasons = code && Object.prototype.hasOwnProperty.call(SESSION_ERROR_REASONS, code)
      ? SESSION_ERROR_REASONS[code]
      : null;
    return {
      code: code,
      reason: allowedReasons && reason && Object.prototype.hasOwnProperty.call(allowedReasons, reason)
        ? reason
        : null
    };
  }

  function isKnownSessionErrorCode(code) {
    return Boolean(code) &&
      Object.prototype.hasOwnProperty.call(SESSION_ERROR_CODES, code);
  }

  function retryAfterMs(result) {
    var header = result && result.retryAfter;
    var value = header && header.trim();
    if (value && /^-?\d+$/.test(value)) {
      var seconds = Number(value);
      return seconds >= 0
        ? seconds * 1000
        : SESSION_RETRY_AFTER_FALLBACK_MS;
    }
    var retryAt = value ? Date.parse(value) : NaN;
    return isNaN(retryAt)
      ? SESSION_RETRY_AFTER_FALLBACK_MS
      : Math.max(0, retryAt - Date.now());
  }

  function createRetryLineage() {
    return {
      transportRetries: 0,
      rateLimited: 0,
      unreachableHintLogged: false,
      // Date.now() before which a server's Retry-After (rate_limited or a 503)
      // asked for no new attempt, and that wait's length, which bounds the
      // hold if the clock goes back.
      notBefore: 0,
      notBeforeMs: 0
    };
  }

  // The Retry-After of a 503, or null. Only whole non-negative seconds count:
  // an HTTP date depends on the visitor's clock, and an unreadable value must
  // leave the transport back-off (and its wake) as it was. retryAfterMs keeps
  // its own fallback for rate_limited, which the link page copies verbatim.
  function serverRetryAfterMs(result) {
    var value = result && result.status === 503 && result.retryAfter && result.retryAfter.trim();
    return value && /^\d+$/.test(value) ? Number(value) * 1000 : null;
  }

  // The lineage carries the back-off position, the rate-limit budget and the
  // server's not-before deadline across operations. Exchange owns its lineage
  // at controller scope, and reconnect keeps one per reconnect token, so
  // bfcache can replace a network operation without restarting the back-off
  // or skipping the server's wait.
  function withRetry(makeRequest, policy, signal, onRetry, lineage, wake) {
    var retry = lineage || createRetryLineage();

    // A rate_limited wait: the server asked for it, so no wake shortens it.
    function retryAfter(wait, code) {
      if (onRetry) onRetry(code);
      return sessionDelay(wait, signal, null).then(run);
    }

    // Waits `floorMs`, which no wake shortens, then the rest of `waitMs`,
    // which a wake may end; a wake during the floor ends the rest as soon as
    // the floor is over. Aborting the operation ends either.
    function delayWithFloor(floorMs, waitMs) {
      if (!(floorMs > 0)) return sessionDelay(waitMs, signal, wake);
      var woke = false;
      var unsubscribe = wake ? wake.subscribe(function () { woke = true; }) : null;
      function stopListening() {
        if (unsubscribe) unsubscribe();
      }
      return sessionDelay(floorMs, signal, null).then(function () {
        stopListening();
        if (woke || waitMs <= floorMs) return undefined;
        return sessionDelay(waitMs - floorMs, signal, wake);
      }, function (error) {
        stopListening();
        throw error;
      });
    }

    // Never gives up. A wake runs the next attempt at once; if it fails, the
    // back-off continues where it was. An overloaded server answers 503 with
    // Retry-After, how long to stay away: that wait (up to the rate-limit
    // cap) is a floor no wake shortens, and when it is the longer term the
    // clients refused together are spread beyond it, a part a wake may end.
    // This relies on such a 503 having done no work, so the reconnect token it
    // was sent with is still good after the wait.
    function retryTransport(mayHaveReachedServer, result) {
      retry.transportRetries += 1;
      var wait = sessionRetryDelayMs(policy, retry.transportRetries, Math.random());
      var asked = serverRetryAfterMs(result);
      var floor = asked === null ? 0 : Math.min(asked, policy.maxRateLimitWaitMs);
      if (floor > wait) wait = sessionSpreadDelayMs(policy, floor, Math.random());
      if (mayHaveReachedServer) wait = Math.min(wait, policy.maxDelayAfterTimeoutMs);
      retry.notBefore = floor > 0 ? Date.now() + floor : 0;
      retry.notBeforeMs = floor;
      if (onRetry) onRetry('network_unavailable');
      return delayWithFloor(floor, wait).then(run);
    }

    // A fetch the browser rejects outright looks the same whether the backend
    // is down or the host page blocks the request (CSP connect-src, CORS),
    // and only the first goes away on its own. Say so once per lineage.
    function noteRejectedFetch(error) {
      if (!error || error.name !== 'TypeError' || retry.unreachableHintLogged) return;
      if (retry.transportRetries < policy.unreachableHintAfter) return;
      retry.unreachableHintLogged = true;
      logSession(
        'warn',
        'session requests keep failing before reaching ' + host +
          '; if the backend is up, check that the page\'s Content-Security-Policy connect-src and CORS allow it',
        'network_unavailable'
      );
    }

    function run() {
      if (signal.aborted) return Promise.reject(sessionAbortError());
      return makeRequest(SESSION_TIMEOUT_MS).then(function (result) {
        if (signal.aborted) throw sessionAbortError();
        var code = sessionErrorEnvelope(result).code;
        if (code === 'rate_limited') {
          var wait = retryAfterMs(result);
          if (retry.rateLimited >= policy.maxRateLimitRetries ||
              wait >= policy.maxRateLimitWaitMs) {
            return result;
          }
          retry.rateLimited += 1;
          // The server asked for at least this wait; neither a wake nor an
          // operation that replaces this one (bfcache) shortens it. The spread
          // stays under maxRateLimitWaitMs so that a wait the check above
          // accepted never exceeds the give-up bound.
          retry.notBefore = Date.now() + wait;
          retry.notBeforeMs = wait;
          var room = policy.maxRateLimitWaitMs - 1 - wait;
          var spread = sessionSpreadDelayMs(policy, wait, Math.random()) - wait;
          return retryAfter(wait + Math.max(0, Math.min(spread, room)), 'rate_limited');
        }
        if (!isKnownSessionErrorCode(code) && result.status >= 500) {
          return retryTransport(result.status === 504, result);
        }
        return result;
      }, function (error) {
        if (signal.aborted) throw error;
        noteRejectedFetch(error);
        // The operation signal is live, so an AbortError is the request timeout.
        return retryTransport(Boolean(error) && error.name === 'AbortError');
      });
    }

    // An operation that replaces one still inside a server's Retry-After (a
    // bfcache restore) waits only what is left of it.
    var heldMs = Math.min(retry.notBefore - Date.now(), retry.notBeforeMs);
    return heldMs > 0 ? sessionDelay(heldMs, signal, null).then(run) : run();
  }

  // Single mode branch point: a delegated context grant switches the whole
  // identity channel. Either factory returns null after reporting a
  // fail-closed integration error, in which case nothing is rendered at all.
  var mode = scriptTag.hasAttribute('data-encrypted-context')
    ? createSessionMode(scriptTag, host)
    : createGuestMode(scriptTag, host);
  if (!mode) {
    return;
  }

  // Visual Configurations
  var buttonSize = scriptTag.getAttribute('data-button-size') || '60px';
  var buttonColor = scriptTag.getAttribute('data-button-color') || '#000';
  var iconColor = scriptTag.getAttribute('data-icon-color') || '#fff';
  var panelBgColor = scriptTag.getAttribute('data-panel-bg-color') || '#fff';

  // data-hide-launcher="true" hides the floating launcher, for a page that
  // opens and closes the chat from its own control. Read once, at load. Only
  // "true" (trimmed, any case) hides it; a missing, empty or "false" value
  // keeps it quietly, and any other value warns and keeps it.
  var hideLauncherRaw = (scriptTag.getAttribute('data-hide-launcher') || '').trim().toLowerCase();
  var hideLauncher = hideLauncherRaw === 'true';
  if (hideLauncherRaw && hideLauncherRaw !== 'true' && hideLauncherRaw !== 'false') {
    console.warn('Xagent Widget: data-hide-launcher must be "true" or "false"; showing the launcher.');
  }

  // Read by use-websocket.ts off the iframe URL, where it outranks the browser
  // zone. Optional: absent means the iframe URL is unchanged.
  var embedTimezone = (scriptTag.getAttribute('data-timezone') || '').trim();
  var embedShowToolCalls = scriptTag.getAttribute('data-show-tool-calls') === 'true';

  // Appends name=value with the right separator. The value must already be
  // encoded by the caller.
  function appendParam(url, name, value) {
    return url + (url.indexOf('?') === -1 ? '?' : '&') + name + '=' + value;
  }

  function withTimezone(url) {
    if (!embedTimezone) return url;
    var encoded;
    try {
      // A lone UTF-16 surrogate survives trim() and makes encodeURIComponent
      // throw; the override must degrade to the browser/UTC path, never abort
      // iframe setup.
      encoded = encodeURIComponent(embedTimezone);
    } catch {
      return url;
    }
    return appendParam(url, 'timezone', encoded);
  }

  // The microphone is delegated to the chat iframe, and its URL marked with
  // voice=1, unless the site sets data-voice="false". "true", an empty value,
  // or no attribute all delegate it; any other value is treated as "false" and
  // logs a warning. voice=1 is an unsigned hint that any page can add to the
  // URL itself: it only says this script delegated the microphone. Whether
  // voice calls are offered is decided by the server (the voice switch of the
  // agent, workforce or grant, and whether the voice models are available),
  // which the chat page reads at login or from the session payload, and which
  // the voice endpoints check again on every request.
  var embedVoiceRaw = (scriptTag.getAttribute('data-voice') || '').trim().toLowerCase();
  var embedVoice = embedVoiceRaw === '' || embedVoiceRaw === 'true';
  if (embedVoiceRaw && embedVoiceRaw !== 'true' && embedVoiceRaw !== 'false') {
    console.warn('Xagent Widget: data-voice must be "true" or "false"; treating it as "false", so this page offers no voice calls.');
  }

  function withVoice(url) {
    if (!embedVoice) return url;
    return appendParam(url, 'voice', '1');
  }

  // Panel width: resizable via the left-edge drag handle, persisted across
  // reloads. Inline width is only ever applied above MOBILE_BREAKPOINT --
  // below it the CSS media query owns sizing, and inline width would win
  // over that media query by specificity if left in place.
  var WIDTH_STORAGE_KEY = 'xagent_widget_width';
  var DEFAULT_PANEL_WIDTH = 380;
  var MIN_PANEL_WIDTH = 320;
  var MAX_PANEL_WIDTH = 720;
  var MOBILE_BREAKPOINT = 480;
  var HORIZONTAL_VIEWPORT_MARGIN = 40;

  // window.innerWidth includes a classic (non-overlay) scrollbar's own
  // width, but the CSS media query below measures the viewport itself -- on
  // a desktop browser with a visible scrollbar those two can disagree by a
  // few pixels right at the boundary. matchMedia asks the CSS engine the
  // same question directly, so it can never drift from it; fall back to the
  // innerWidth comparison only where matchMedia itself is unavailable (this
  // project's own jsdom test environment has no matchMedia at all).
  var mobileMediaQuery = typeof window.matchMedia === 'function'
    ? window.matchMedia('(max-width: ' + MOBILE_BREAKPOINT + 'px)')
    : null;

  function isMobileViewport() {
    return mobileMediaQuery ? mobileMediaQuery.matches : window.innerWidth <= MOBILE_BREAKPOINT;
  }

  function clampPanelWidth(width) {
    var viewportMax = window.innerWidth - HORIZONTAL_VIEWPORT_MARGIN;
    return Math.min(Math.max(width, MIN_PANEL_WIDTH), Math.min(MAX_PANEL_WIDTH, viewportMax));
  }

  function readStoredWidth() {
    var raw;
    try {
      raw = localStorage.getItem(WIDTH_STORAGE_KEY);
    } catch (e) {
      return DEFAULT_PANEL_WIDTH;
    }
    var parsed = raw ? parseInt(raw, 10) : NaN;
    // Bounds-check against the static MIN/MAX only (never the viewport --
    // that's applyPanelWidth's job) so a corrupted or stale-schema stored
    // value self-heals on the next load instead of being echoed back forever.
    if (isNaN(parsed) || parsed < MIN_PANEL_WIDTH || parsed > MAX_PANEL_WIDTH) {
      return DEFAULT_PANEL_WIDTH;
    }
    return parsed;
  }

  function persistWidth(width) {
    try {
      localStorage.setItem(WIDTH_STORAGE_KEY, String(width));
    } catch (e) {
      // Storage can be unavailable (private browsing, quota); resizing still
      // works for the session, it just won't survive a reload.
    }
  }

  // Raw preferred width, deliberately NOT clamped here: applyPanelWidth below
  // clamps only for rendering, without writing the clamped value back here,
  // so a viewport narrower than the stored preference at load never
  // overwrites it (e.g. via a later, otherwise-unmoved drag release).
  var panelWidth = readStoredWidth();
  // Declared here, next to the other panel-sizing state, even though it's
  // first read (via var hoisting) much later in applyPanelWidth() below --
  // that read only works today because the value is `undefined` (falsy)
  // until this line runs; keep it here so a future var -> let/const
  // conversion can't turn it into a load-time ReferenceError.
  var isExpanded = false;

  // Styles
  var style = document.createElement('style');
  style.innerHTML = `
    .xagent-widget-container {
      position: fixed;
      bottom: 20px;
      right: 20px;
      z-index: 999999;
      font-family: system-ui, -apple-system, sans-serif;
    }

    .xagent-widget-fab {
      width: ${buttonSize};
      height: ${buttonSize};
      border-radius: 50%;
      background-color: ${buttonColor};
      color: ${iconColor};
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
      transition: transform 0.2s ease, opacity 0.2s ease;
      border: none;
      outline: none;
      padding: 0;
    }

    .xagent-widget-fab:hover {
      transform: scale(1.05);
      opacity: 0.9;
    }

    .xagent-widget-fab svg {
      width: calc(${buttonSize} * 0.53);
      height: calc(${buttonSize} * 0.53);
      fill: currentColor;
    }

    /* An owner-set launcher icon fills the round button. */
    .xagent-widget-fab img {
      display: block;
      width: 100%;
      height: 100%;
      border-radius: 50%;
      object-fit: cover;
    }

    /* Held invisible (still laid out, so the page does not shift) while the
       owner-set appearance loads, so visitors never see the default colors
       flash first; revealLauncher() ends it. */
    .xagent-widget-fab-pending {
      visibility: hidden;
    }

    /* data-hide-launcher. On desktop the panel keeps the launcher's space
       below it, because that is where the fallback launcher reappears;
       dropping the offset would make the panel jump when the header mounts,
       or cover the fallback. The launcher still shows while the panel is open
       and the chat has not confirmed its own header close control
       (widget_chrome_ready in onChromeMessage): loading, auth-failure and
       degraded states render no header, and the visitor must always be
       able to close the panel. */
    .xagent-widget-launcher-hidden .xagent-widget-fab {
      display: none;
    }

    .xagent-widget-launcher-hidden .xagent-widget-panel.open:not(.xagent-widget-chrome-ready) ~ .xagent-widget-fab {
      display: flex;
    }

    .xagent-widget-fab-enter {
      animation: xagent-widget-fab-enter 0.3s ease-out backwards;
    }

    /* Repeats the entrance so adding the pulse keeps it: the enter class stays
       on until the panel opens, so a pulse that arrives after the entrance
       finds the same animation name already finished and does not replay it.
       openPanel() drops both classes, so the mobile rule that hides the
       launcher while the panel is open cannot replay them either. */
    .xagent-widget-fab-pulse {
      animation: xagent-widget-fab-enter 0.3s ease-out backwards,
        xagent-widget-fab-pulse 1.6s ease-out 0.5s 3;
    }

    @keyframes xagent-widget-fab-enter {
      from {
        opacity: 0;
        transform: scale(0.6);
      }
    }

    @keyframes xagent-widget-fab-pulse {
      0% {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15),
          0 0 0 0 var(--xagent-widget-pulse-color, rgba(0, 0, 0, 0.35));
      }
      70%,
      100% {
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15), 0 0 0 14px rgba(0, 0, 0, 0);
      }
    }

    @media (prefers-reduced-motion: reduce) {
      .xagent-widget-fab-enter,
      .xagent-widget-fab-pulse {
        animation: none;
      }
    }

    .xagent-widget-panel {
      /* Pin the box model so the resize drag's width math (which reads
         computed CSS width) can't drift from the host page's own
         box-sizing default. */
      box-sizing: border-box;
      position: absolute;
      bottom: calc(${buttonSize} + 20px);
      right: 0;
      width: ${DEFAULT_PANEL_WIDTH}px;
      height: 600px;
      /* The panel's bottom edge sits buttonSize + 40px above the viewport
         bottom (container's own 20px, plus the panel's own bottom offset
         above -- both referenced from the rule right above), so that's the
         most height can grow to before the top edge goes off-screen. */
      max-height: calc(100vh - ${buttonSize} - 40px);
      background: ${panelBgColor};
      border-radius: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
      overflow: hidden;
      opacity: 0;
      visibility: hidden;
      transform: translateY(20px);
      transition: opacity 0.3s ease, transform 0.3s ease, visibility 0.3s;
      border: 1px solid rgba(0,0,0,0.1);
    }

    .xagent-widget-panel.open {
      opacity: 1;
      visibility: visible;
      transform: translateY(0);
    }

    .xagent-widget-iframe {
      width: 100%;
      height: 100%;
      border: none;
      background: transparent;
    }

    .xagent-widget-resize-handle {
      position: absolute;
      top: 0;
      left: 0;
      bottom: 0;
      width: 6px;
      cursor: ew-resize;
      z-index: 2;
      touch-action: none;
    }

    .xagent-widget-resize-handle:hover,
    .xagent-widget-resize-handle:active {
      background: rgba(0, 0, 0, 0.15);
    }

    /* visibility transitions keep an element hit-testable for the whole
       transition (per spec, as long as either end is 'visible') -- without
       this, a closed-but-still-fading panel stays clickable/touchable for
       the ~300ms fade, silently swallowing input meant for whatever's
       underneath it on the host page. On mobile this covers the entire
       viewport, not just the small desktop popup's footprint. */
    .xagent-widget-panel:not(.open) {
      pointer-events: none;
    }

    /* Same transition-visibility gap as above, applied to the resize handle
       specifically: without this it stays draggable and cursor-hinting
       during that window even though the panel is already fading out. */
    .xagent-widget-panel:not(.open) .xagent-widget-resize-handle {
      display: none;
    }

    /* Toggled by acquireScrollLock/releaseScrollLock below, on whichever
       element document.scrollingElement says actually scrolls the document
       (see scrollLockTarget's own comment), while the mobile full-screen
       panel is open. !important so it reliably wins over a host page's own
       inline overflow write on that element -- this lock deliberately never
       reads or writes that shared value itself, so it can neither be fooled
       by, nor interfere with, a host page's own separate scroll-lock
       mechanism. */
    .xagent-widget-scroll-locked {
      overflow: hidden !important;
    }

    /* Expand mode jumps straight to the same max width the drag-resize
       handle already clamps to, rather than a separate arbitrary size. The
       exact logical complement of the max-width block below (not a
       min-width one pixel above it, which would leave a sub-pixel gap
       neither query matches), so its two-class selector can never outrank
       the mobile layout by specificity alone -- structurally impossible to
       apply under the mobile breakpoint at all. */
    @media not all and (max-width: ${MOBILE_BREAKPOINT}px) {
      .xagent-widget-panel.expanded {
        /* Same viewport clamp the drag-resize handle already enforces via
           clampPanelWidth() -- a flat 720px would push the right-anchored
           panel (and its left-edge resize handle) off the left of the
           screen on any supported desktop width narrower than 760px. */
        width: min(${MAX_PANEL_WIDTH}px, 100vw - ${HORIZONTAL_VIEWPORT_MARGIN}px);
        height: calc(100vh - ${buttonSize} - 40px);
      }

      /* Dragging the handle sets an inline width that would win over (and
         desync from) the expanded class's own width by specificity. */
      .xagent-widget-panel.expanded .xagent-widget-resize-handle {
        display: none;
      }
    }

    @media (max-width: ${MOBILE_BREAKPOINT}px) {
      .xagent-widget-panel {
        position: fixed;
        inset: 0;
        width: 100%;
        height: 100%;
        max-height: 100%;
        /* Dynamic viewport units track a mobile browser's address-bar
           show/hide (under the default interactive-widget=resizes-visual
           behavior this widget doesn't override, an on-screen keyboard
           opening does NOT change dvh on either iOS Safari or Android
           Chrome); browsers that don't parse dvh at all ignore these two
           lines entirely and keep the 100% fallback above. */
        height: 100dvh;
        max-height: 100dvh;
        border: none;
        border-radius: 0;
        box-shadow: none;
        /* The safe-area padding strips below have no scrollable content of
           their own -- without this, a touch-drag starting on one of them
           can chain into scrolling the host page hidden behind this "modal"
           instead of doing nothing, even with body scroll separately locked
           in JS (a known gap in body-only overflow:hidden on iOS Safari). */
        overscroll-behavior: none;
        /* Full-screen means edge-to-edge, including under a notch/home
           indicator or, in landscape, a side notch -- the fallback keeps
           unsupporting browsers at 0. */
        padding-top: env(safe-area-inset-top, 0px);
        padding-bottom: env(safe-area-inset-bottom, 0px);
        padding-left: env(safe-area-inset-left, 0px);
        padding-right: env(safe-area-inset-right, 0px);
      }

      .xagent-widget-resize-handle {
        display: none;
      }

      /* The container (not the FAB itself) is what anchors the fallback
         FAB's on-screen position -- the panel's own safe-area padding above
         has no effect on it, so without this a notch/home-indicator inset
         wider than the base 20px can leave part of the touch target inside
         that unsafe area while the child hasn't confirmed readiness. */
      .xagent-widget-container {
        bottom: calc(20px + env(safe-area-inset-bottom, 0px));
        right: calc(20px + env(safe-area-inset-right, 0px));
      }

      /* The panel and the FAB are stacking siblings inside the same
         z-index:999999 container -- a position:fixed panel always paints
         above a plain in-flow (position:static, the FAB's default) sibling
         regardless of DOM order, so without this the fixed full-screen panel
         would visually cover, and fail hit-testing against, the FAB in every
         state below that intentionally keeps it as the fallback close
         control. */
      .xagent-widget-fab {
        position: relative;
        z-index: 1;
      }

      /* Hide the FAB only once the iframe has confirmed (via
         widget_chrome_ready in onChromeMessage) that its own in-header
         close control is actually mounted -- loading, auth-failure, and
         degraded/terminal Session states render no header at all, and
         without this guard the FAB would disappear as soon as the panel
         opens regardless, leaving a full-screen overlay with no dismiss
         action at all in those states. */
      .xagent-widget-panel.open.xagent-widget-chrome-ready ~ .xagent-widget-fab {
        display: none;
      }
    }
  `;
  document.head.appendChild(style);

  // Container
  var container = document.createElement('div');
  container.className = 'xagent-widget-container';
  if (hideLauncher) container.classList.add('xagent-widget-launcher-hidden');

  // Panel
  var panel = document.createElement('div');
  panel.className = 'xagent-widget-panel';

  // Iframe
  var iframe = document.createElement('iframe');
  iframe.className = 'xagent-widget-iframe';
  // The chat is cross-origin to the host page, so the embedder must delegate
  // each powerful feature here. clipboard-write: without it the chat's copy
  // buttons could only rely on the legacy execCommand fallback. microphone:
  // needed for voice calls. Delegating it only lets the chat page request the
  // microphone, which it does only after the visitor starts a call, and the
  // visitor still has to agree in the browser's permission prompt. It is
  // delegated unless the site sets data-voice="false".
  iframe.setAttribute('allow', embedVoice ? 'clipboard-write; microphone' : 'clipboard-write');
  panel.appendChild(iframe);

  // Left-edge resize handle
  var resizeHandle = document.createElement('div');
  resizeHandle.className = 'xagent-widget-resize-handle';
  panel.appendChild(resizeHandle);

  // Clamp on render rather than mutating panelWidth here: a temporary narrow
  // viewport (a shrunk window, a rotated device) must not permanently shrink
  // the user's stored preference once the viewport widens again.
  function applyPanelWidth() {
    // Expand mode's own CSS rule owns width while active; setting an inline
    // width here would outrank it by specificity regardless of viewport,
    // desyncing the panel's width from its still-expanded height -- a plain
    // window resize that stays well above the mobile breakpoint still calls
    // this via onWindowResize below. collapsePanel() calls this itself,
    // after already flipping isExpanded false, specifically to restore the
    // width this skips while expanded.
    if (isExpanded) return;
    panel.style.width = isMobileViewport() ? '' : clampPanelWidth(panelWidth) + 'px';
  }
  applyPanelWidth();

  var dragState = null;
  // Set once this instance is torn down (panelRemovalObserver below) so a
  // stray pointerdown can never start a new, permanently uncleanable drag --
  // e.g. if a host SPA re-inserts this same panel node into the DOM after
  // removing it, which flips panel.isConnected back to true but does not
  // re-arm the (already-disconnected) observer or any removed listener.
  var torndown = false;

  resizeHandle.addEventListener('pointerdown', function (event) {
    // event.button is 0 for touch/pen contact and the primary mouse button;
    // a nonzero value here is a right-click, middle-click, or pen barrel
    // button, none of which should start a resize. Guard against a
    // non-numeric value (a synthetic event with no button field) the same
    // way: only a real, explicit non-primary button should block the drag.
    // Ignore a second simultaneous pointer (e.g. a touchscreen device) so it
    // can't hijack dragState mid-drag and strand the first pointer's cleanup.
    // The injected stylesheet already hides the handle while the panel is
    // closed (see .xagent-widget-panel:not(.open) above), but a host page
    // whose CSP blocks that inline <style> would leave it visually
    // draggable with no CSS backing it up -- check the open class directly
    // too, as defense in depth that doesn't depend on the stylesheet loading.
    if (torndown || isMobileViewport() || isExpanded || dragState || (event.button || 0) !== 0 || !panel.classList.contains('open')) return;
    dragState = {
      pointerId: event.pointerId,
      startX: event.clientX,
      // getBoundingClientRect().width is always border-box regardless of
      // box-sizing, but panel.style.width sets content-box width unless
      // box-sizing: border-box is in effect -- computed style avoids that
      // mismatch (a jump by the border width on every drag start) even if
      // something on the host page ends up overriding our own box-sizing rule.
      startWidth: parseInt(window.getComputedStyle(panel).width, 10) || DEFAULT_PANEL_WIDTH,
      // The drag's live candidate. panelWidth itself is never written until
      // a real release commits it (see finishDrag) -- cancelling a drag
      // (blur, a mid-drag viewport change, pointercancel, DOM removal) then
      // needs no rollback of anything, since the committed preference was
      // never touched in the first place.
      lastWidth: null,
      // Whether this drag ever visibly rendered a width other than
      // startWidth -- a release with this still false is a no-op (a plain
      // click, or a drag fully absorbed by the viewport ceiling) and must
      // leave the existing preference alone rather than re-commit whatever
      // startWidth happened to be.
      moved: false,
      originalCursor: document.body.style.cursor,
      originalUserSelect: document.body.style.userSelect
    };
    // Optimization, not the drag's only path: pointermove/pointerup/
    // pointercancel are bound to `document` below specifically so the drag
    // still works if this capture silently fails.
    try {
      resizeHandle.setPointerCapture(event.pointerId);
    } catch (e) {}
    document.body.style.cursor = 'ew-resize';
    document.body.style.userSelect = 'none';
    // Without this, the iframe (a sibling of the handle, not an ancestor)
    // would intercept pointer events once the cursor moves over it mid-drag;
    // disabling its pointer-events lets those events fall through to panel
    // and bubble to the document-level listeners below instead of stalling
    // on the iframe.
    iframe.style.pointerEvents = 'none';
    event.preventDefault();
  });

  function onPointerMove(event) {
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    // Panel is right-anchored, so dragging the left edge left (clientX
    // decreasing) should grow the panel.
    var delta = dragState.startX - event.clientX;
    var candidate = clampPanelWidth(dragState.startWidth + delta);
    panel.style.width = candidate + 'px';
    dragState.lastWidth = candidate;
    // A drag that started already pinned to the viewport ceiling (the raw
    // preference is wider than what currently fits) and never visibly moves
    // the render away from that ceiling hasn't expressed a new choice --
    // leave the existing preference alone rather than re-committing the
    // ceiling value on release. Always tracking the *latest* candidate here
    // (not a running min/max across the drag) is what makes an overshoot
    // that gets corrected back commit the corrected value, not the peak.
    if (candidate !== dragState.startWidth) dragState.moved = true;
  }

  function restoreDragSideEffects() {
    // Only restore if nothing else changed it in the meantime -- a host page
    // that set its own userSelect/cursor after this drag started (e.g. while
    // rebuilding its own UI mid-drag) must not have that value clobbered by
    // a stale snapshot from before it ran.
    if (document.body.style.userSelect === 'none') {
      document.body.style.userSelect = dragState.originalUserSelect;
    }
    if (document.body.style.cursor === 'ew-resize') {
      document.body.style.cursor = dragState.originalCursor;
    }
    iframe.style.pointerEvents = '';
    // The browser normally releases capture implicitly on pointerup/
    // pointercancel, but not on blur or a plain resize event -- release
    // explicitly so a drag ended that way can't keep this pointer's future
    // events (and thus other elements on the host page) captured to the
    // handle until an eventual real pointerup arrives.
    try {
      resizeHandle.releasePointerCapture(dragState.pointerId);
    } catch (e) {}
  }

  // A real release (pointerup/pointercancel... see below) commits whatever
  // was last rendered; any other way a drag ends only cancels. Both share
  // this one path so the guard, cleanup, and re-render can't drift apart
  // between the two the way they did across earlier rounds.
  function finishDrag(commit, event) {
    if (!dragState || (event && event.pointerId !== dragState.pointerId)) return;
    restoreDragSideEffects();
    // dragState.moved false means this release never actually rendered a
    // different width (a plain click, or a drag fully absorbed by the
    // viewport ceiling) -- leave the existing preference untouched rather
    // than re-committing startWidth as if it were a real choice. Skip
    // committing entirely once the panel has left the DOM: any width here
    // reflects a stale, no-longer-visible instance rather than a choice the
    // user can still see or reconsider.
    if (commit && dragState.moved && panel.isConnected) {
      panelWidth = dragState.lastWidth;
      persistWidth(panelWidth);
    }
    dragState = null;
    applyPanelWidth();
  }
  function endDrag(event) {
    finishDrag(true, event);
  }
  // Cancels rather than commits: window blur, a viewport change invalidating
  // this drag's frozen geometry, DOM removal, and pointercancel (an
  // involuntary interruption -- a touch gesture reinterpreted as a scroll,
  // an OS-level interrupt, capture lost to another element -- rather than
  // the user confirming a release) are none of them the user releasing the
  // handle, so none of them persist a width.
  function cancelDrag(event) {
    finishDrag(false, event);
  }
  document.addEventListener('pointermove', onPointerMove);
  document.addEventListener('pointerup', endDrag);
  document.addEventListener('pointercancel', cancelDrag);

  function onWindowBlur() {
    // Focus moving into this widget's own iframe (e.g. the chat composer
    // autofocusing) also fires a parent-window blur; the window itself
    // hasn't actually lost focus, so this isn't the interruption below
    // exists for.
    if (document.hasFocus()) return;
    // A drag released off-window (e.g. Alt+Tab away mid-drag) never delivers
    // pointerup/pointercancel, which would otherwise strand userSelect:
    // 'none' on the host page indefinitely. A no-op when no drag is active.
    cancelDrag();
  }
  window.addEventListener('blur', onWindowBlur);

  var lastViewportWidth = window.innerWidth;
  function onWindowResize() {
    var currentViewportWidth = window.innerWidth;
    var widthChanged = currentViewportWidth !== lastViewportWidth;
    lastViewportWidth = currentViewportWidth;
    // Only a horizontal change affects anything here -- isMobileViewport()/
    // clampPanelWidth() and a drag's frozen startX/startWidth anchors all
    // depend solely on innerWidth. A resize event with an unchanged
    // innerWidth (e.g. a mobile on-screen keyboard opening, which only moves
    // innerHeight) must be a complete no-op: applyPanelWidth() would just
    // re-render the same value when idle, but during an active drag it would
    // clobber the live preview (it always renders from the last *committed*
    // width, not dragState's in-progress one) without actually cancelling
    // the drag -- worse than doing nothing.
    if (!widthChanged) return;
    applyPanelWidth();
    // Crossing the breakpoint while open -- realistically a device rotation,
    // since virtually every phone's landscape width already exceeds it --
    // must re-evaluate the lock either way, not just apply it once at open.
    applyScrollLock();
    // A genuine width change mid-drag invalidates this drag's frozen startX/
    // startWidth anchors -- rather than let a later pointermove misread the
    // viewport's own movement as the user shrinking the panel (and persist
    // that on release), end the drag cleanly here. The user can just grab
    // the handle again if they still want to resize.
    cancelDrag();
    // A resize can carry an already-expanded panel across the mobile
    // breakpoint just as easily as a click can arrive there in the first
    // place. The .expanded CSS rule stops applying (it's scoped above the
    // breakpoint), so the panel would render as a plain mobile-sized panel
    // while isExpanded stays true on both sides -- then widening back past
    // the breakpoint with no further click reactivates the CSS rule and
    // silently snaps the panel back to full size, the exact thing
    // expandPanel()'s own mobile guard exists to prevent for a fresh
    // request. Force the same correction path a click-time rejection uses.
    if (isExpanded && isMobileViewport()) {
      collapsePanel();
      if (iframe.contentWindow) {
        iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_expand_rejected' }, host);
      }
    }
  }
  window.addEventListener('resize', onWindowResize);

  // Teardown the instant the panel leaves the DOM (a microtask later, per
  // MutationObserver) -- covers both leak prevention (the listeners above
  // are otherwise GC roots keeping this whole closure, panel included, alive
  // indefinitely) and the drag-interrupted-by-removal case (blur alone
  // doesn't fire just because a host SPA removes the widget, so waiting for
  // it would leave userSelect stranded on the host page until an unrelated
  // future blur happens to occur, if ever). Matches the isConnected-driven
  // detection this file already uses for the session controller's own
  // listeners.
  var panelRemovalObserver = new MutationObserver(function () {
    if (panel.isConnected) return;
    torndown = true;
    // open() falls back to an older live instance from now on, and nothing
    // this instance still holds can be delivered.
    openMessages = [];
    var openTargets = xagentOpenTargets();
    var openTargetIndex = openTargets.indexOf(openTarget);
    if (openTargetIndex !== -1) openTargets.splice(openTargetIndex, 1);
    panelRemovalObserver.disconnect();
    window.removeEventListener('resize', onWindowResize);
    window.removeEventListener('blur', onWindowBlur);
    window.removeEventListener('message', onChromeMessage);
    window.removeEventListener('pagehide', cancelVoiceStart);
    document.removeEventListener('visibilitychange', cancelVoiceStart);
    document.removeEventListener('pointermove', onPointerMove);
    document.removeEventListener('pointerup', endDrag);
    document.removeEventListener('pointercancel', cancelDrag);
    cancelDrag();
    // A host SPA removing the widget while open must not leave the host
    // page's own scroll stranded locked -- there'd be nothing left to
    // reopen and unlock it.
    var wasOpen = isOpen;
    isOpen = false;
    applyScrollLock();
    // Belt-and-suspenders for a host SPA that re-inserts this same node
    // later (torndown permanently blocks a new drag regardless, but without
    // this the handle would still show its ew-resize cursor and hover
    // highlight, looking interactive while doing nothing).
    resizeHandle.style.display = 'none';
    // Same belt-and-suspenders, but for a much worse failure mode on
    // reinsertion: fab.onclick and the iframe's own postMessage close
    // channel are BOTH permanently guarded by torndown now, so a reinserted
    // node that still carried a stale 'open'/'xagent-widget-chrome-ready'
    // class from before teardown would render a full-screen mobile overlay
    // with no way left to dismiss it. Clearing them here means a reinserted
    // node always starts fully closed; hiding the FAB keeps a now-
    // permanently-inert control from looking like it still does something.
    panel.classList.remove('open', 'xagent-widget-chrome-ready');
    fab.style.display = 'none';
    // A host control that mirrors the panel must not stay "open" for a
    // widget that is gone.
    if (wasOpen) announceOpenChange();
  });

  // FAB
  var fab = document.createElement('button');
  fab.className = 'xagent-widget-fab';
  // Chat icon SVG
  var chatIcon = '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M20 2H4c-1.1 0-2 .9-2 2v18l4-4h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z"/></svg>';
  // Minimize icon SVG (shown while the panel is open)
  var minimizeIcon = '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M16.59 8.59L12 13.17 7.41 8.59 6 10l6 6 6-6z"/></svg>';

  // Owner-set launcher appearance, applied over the data-button-color /
  // data-icon-color attributes and the defaults: an owner's saved value wins,
  // so changing it in the dashboard needs no embed code change. A widget-key
  // embed reads it from GET /api/widget/appearance; a session embed gets it
  // with the agent in each session exchange and reconnect. Every value is
  // checked again here before it is used.
  var LAUNCHER_APPEARANCE_TIMEOUT_MS = 1500;
  var HEX_COLOR = /^#[0-9a-fA-F]{6}$/;
  var LAUNCHER_ICON_PATH =
    /^\/uploads\/widget_appearance\/(agent|workforce)_\d+_[0-9a-f]{32}\.(png|jpg|webp)$/;
  var SHORT_HEX_COLOR = /^#([0-9a-fA-F])([0-9a-fA-F])([0-9a-fA-F])$/;
  var launcherIconSrc = null;
  // An owner icon that failed to load; it is not tried again on a later
  // appearance that names it.
  var brokenLauncherIconSrc = null;
  // Only an owner's explicit "pulse" turns the pulse on, so embeds without a
  // saved choice (and the legacy token channel) look as before.
  var launcherPulse = false;
  var launcherRevealed = false;
  var launcherAppearanceTimer = null;

  function showClosedIcon() {
    if (!launcherIconSrc) {
      fab.innerHTML = chatIcon;
      return;
    }
    var img = document.createElement('img');
    img.src = launcherIconSrc;
    img.alt = '';
    // A broken image must not leave a blank button behind, now or on any
    // later close.
    var src = launcherIconSrc;
    img.onerror = function () {
      brokenLauncherIconSrc = src;
      if (launcherIconSrc === src) launcherIconSrc = null;
      if (fab.contains(img)) fab.innerHTML = chatIcon;
    };
    fab.innerHTML = '';
    fab.appendChild(img);
  }

  // The pulse ring in the launcher color: #rgb and #rrggbb directly, any other
  // CSS color (a data-button-color such as "red" or "rgb(...)") through
  // color-mix where the browser has it; otherwise the stylesheet's gray.
  function pulseColor(color) {
    var value = (color || '').trim();
    var short = SHORT_HEX_COLOR.exec(value);
    if (short) {
      value = '#' + short[1] + short[1] + short[2] + short[2] + short[3] + short[3];
    }
    if (HEX_COLOR.test(value)) {
      var rgb = parseInt(value.slice(1), 16);
      return 'rgba(' + ((rgb >> 16) & 255) + ', ' + ((rgb >> 8) & 255) + ', ' +
        (rgb & 255) + ', 0.45)';
    }
    var mixed = 'color-mix(in srgb, ' + value + ' 45%, transparent)';
    var canCheck = window.CSS && typeof window.CSS.supports === 'function';
    if (value && canCheck && window.CSS.supports('color', value) &&
        window.CSS.supports('color', mixed)) {
      return mixed;
    }
    return null;
  }

  function setLauncherPulse(enabled) {
    launcherPulse = enabled;
    if (launcherRevealed) {
      fab.classList.toggle('xagent-widget-fab-pulse', enabled && !hasOpened);
    }
  }

  // Sets the whole launcher look from `appearance`: a field it does not set
  // (or that fails its check) goes back to the attribute value or the
  // default, so a session update after the owner cleared a field drops it.
  // No appearance at all (a failed request) changes nothing.
  function applyLauncherAppearance(appearance) {
    if (!appearance || typeof appearance !== 'object') return;
    var color = HEX_COLOR.test(appearance.launcher_color || '') ? appearance.launcher_color : '';
    fab.style.backgroundColor = color;
    var ring = color ? pulseColor(color) : attributePulseColor;
    if (ring) {
      fab.style.setProperty('--xagent-widget-pulse-color', ring);
    } else {
      fab.style.removeProperty('--xagent-widget-pulse-color');
    }
    fab.style.color = HEX_COLOR.test(appearance.launcher_icon_color || '')
      ? appearance.launcher_icon_color
      : '';
    var iconSrc = LAUNCHER_ICON_PATH.test(appearance.launcher_icon_url || '')
      ? host + appearance.launcher_icon_url
      : null;
    if (iconSrc === brokenLauncherIconSrc) iconSrc = null;
    if (iconSrc !== launcherIconSrc) {
      launcherIconSrc = iconSrc;
      if (!isOpen) showClosedIcon();
    }
    setLauncherPulse(appearance.launcher_animation === 'pulse');
  }

  function revealLauncher() {
    if (launcherRevealed) return;
    launcherRevealed = true;
    fab.classList.remove('xagent-widget-fab-pending');
    fab.classList.add('xagent-widget-fab-enter');
    setLauncherPulse(launcherPulse);
  }

  // Holds the launcher until the appearance arrives (receiveLauncherAppearance)
  // or LAUNCHER_APPEARANCE_TIMEOUT_MS pass, when it is shown with what it has;
  // an appearance that arrives later is still applied.
  function holdLauncherForAppearance() {
    fab.classList.add('xagent-widget-fab-pending');
    launcherAppearanceTimer = setTimeout(revealLauncher, LAUNCHER_APPEARANCE_TIMEOUT_MS);
  }

  // Applies an appearance (null: none, keep the attribute colors and the
  // defaults) and shows the launcher.
  function receiveLauncherAppearance(appearance) {
    if (!torndown) applyLauncherAppearance(appearance);
    clearTimeout(launcherAppearanceTimer);
    revealLauncher();
  }

  // A widget-key embed reads its appearance from the public endpoint. A
  // failed request keeps the attribute colors and the defaults.
  function loadLauncherAppearance(widgetKey) {
    holdLauncherForAppearance();
    var request;
    try {
      request = fetch(
        host + '/api/widget/appearance?widget_key=' + encodeURIComponent(widgetKey),
        { credentials: 'omit' }
      );
    } catch (err) {
      request = Promise.reject(err);
    }
    Promise.resolve(request)
      .then(function (response) {
        return response && response.ok ? response.json() : null;
      })
      .then(receiveLauncherAppearance, function () {
        receiveLauncherAppearance(null);
      });
  }

  var attributePulseColor = pulseColor(scriptTag.getAttribute('data-button-color'));
  if (attributePulseColor) {
    fab.style.setProperty('--xagent-widget-pulse-color', attributePulseColor);
  }
  showClosedIcon();
  // In the no-ready mobile states, this is the only dismiss control the
  // panel has at all -- an unlabeled icon-only button leaves a screen
  // reader user with no way to know what it does. Kept in sync with the
  // icon swap in openPanel/closePanel below.
  fab.setAttribute('aria-label', 'Open chat');

  var isOpen = false;
  var hasOpened = false;
  // Whether this page view's first-open size rule (data-expanded, or an
  // explicit open({ expanded }) in its place) has been spent. Kept apart from
  // hasOpened, which gates data-initial-message delivery instead.
  var initialSizeApplied = false;
  var initialMessageRequested = false;
  var initialMessageDelivered = false;

  // XagentWidget.open() state for this instance: the messages the iframe has
  // not acknowledged, oldest first, posted one at a time from the front;
  // whether the iframe has asked for open messages at least once (it stays set,
  // so a reloaded iframe's next request gets the pending message again); the
  // per-instance id counter; and this instance's entry in the shared target
  // list, set once it registers.
  var OPEN_OPTION_KEYS = ['message', 'expanded', 'continueConversation', 'startVoice'];
  // A mic click is good for one visible open, including the first lazy load.
  // Never queue it with text or replay it on another ready notification.
  var voiceReady = false;
  var voiceUntil = 0;
  function deliverVoiceStart() {
    if (!voiceReady || !voiceUntil || !iframe.contentWindow) return;
    var fresh = Date.now() < voiceUntil;
    voiceUntil = 0;
    if (fresh && isOpen && !document.hidden) {
      iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_voice_start' }, host);
    }
  }
  var openMessages = [];
  var openMessageRequested = false;
  var openMessageSeq = 0;
  var openTarget = null;

  // Non-null exactly while THIS instance owns a reference on the shared lock
  // below, and which element that reference is against -- a second widget
  // script on the same host page (or this one reloaded into an SPA route)
  // runs its own independent copy of this whole closure, so per-instance
  // state alone can't tell whether some other instance still needs the lock
  // this one is about to release.
  var scrollLockedEl = null;

  // document.scrollingElement is whichever element actually scrolls the
  // document (the same thing scrollTop/scrollLeft on it would move) --
  // <html> in standards mode almost always, but <body> in quirks mode, and
  // <html> again (rather than <body>) even when a host page's own CSS
  // leaves <body> as the one with propagation-eligible overflow. Locking
  // document.body directly, as this used to, does nothing on a host page
  // that sets its own overflow on <html> (e.g. html{overflow-y:scroll}, a
  // common technique to avoid scrollbar-width layout shift) -- overflow
  // propagation from body to the viewport only happens when html's own
  // overflow is left at its default 'visible', so an explicit host value on
  // html defeats a body-only lock entirely while the fixed full-screen panel
  // stays pinned over a background that's still freely scrollable.
  function scrollLockTarget() {
    return document.scrollingElement || document.documentElement;
  }

  // The lock is a namespaced CSS class, ref-counted on the element it was
  // applied to (not a module-level variable) -- deliberately NOT the shared
  // overflow value a host page might independently set on that same element
  // for its own scroll-locking. Reading/writing that shared value has no way
  // to tell "the host set this same value independently" apart from "we set
  // it ourselves", which can either unlock a host modal still open behind us
  // or leave our own lock silently defeated by the host releasing its own
  // value. A class only WE add/remove has no such ambiguity, and !important
  // in the rule above means it wins regardless of what the host does to its
  // own style while it's present. Ref-counting still covers multiple widget
  // instances on one page; a body/documentElement swap mid-lock naturally
  // starts a fresh count on the new element.
  function acquireScrollLock() {
    if (scrollLockedEl) return;
    var target = scrollLockTarget();
    if (!target) return;
    var state = target.__xagentScrollLockV2 || (target.__xagentScrollLockV2 = { count: 0 });
    state.count += 1;
    target.classList.add('xagent-widget-scroll-locked');
    scrollLockedEl = target;
  }

  function releaseScrollLock() {
    var target = scrollLockedEl;
    if (!target) return;
    scrollLockedEl = null;
    var state = target.__xagentScrollLockV2;
    if (!state) return;
    state.count -= 1;
    if (state.count > 0) return;
    delete target.__xagentScrollLockV2;
    target.classList.remove('xagent-widget-scroll-locked');
  }

  // The full-screen mobile panel has no scrollable ancestor of its own
  // outside the iframe (the safe-area padding strips are plain background),
  // so a touch-scroll gesture starting there would otherwise fall through to
  // the host page and scroll it invisibly behind the "modal" overlay.
  // Re-evaluated on resize too (see onWindowResize) so rotating a device
  // across the breakpoint while open doesn't strand the lock.
  function applyScrollLock() {
    if (isOpen && isMobileViewport()) {
      acquireScrollLock();
    } else {
      releaseScrollLock();
    }
  }

  // The chat iframe is created lazily: nothing is loaded until the panel is
  // first opened, so visitors who never open the chat hold no connection.
  // Anything that must work while the panel has never been opened (an unread
  // badge, a greeting bubble, a server push) has to live in this parent
  // script; loading the iframe earlier is a design change, not a call site.
  var frameLoadRequested = false;
  function ensureFrameLoaded() {
    if (torndown || frameLoadRequested) return;
    frameLoadRequested = true;
    mode.load(function () { frameLoadRequested = false; });
  }

  // Tells the host page the panel's state (OPEN_CHANGE_EVENT, whose comment
  // covers detail.open and nested events). Called once the open or close has
  // finished, including open()'s message delivery, so a listener sees the
  // state already applied.
  function announceOpenChange() {
    window.dispatchEvent(new CustomEvent(OPEN_CHANGE_EVENT, { detail: { open: isOpen } }));
  }

  // Every open goes through here (the FAB and XagentWidget.open() alike). The
  // first open on this page view applies data-expanded here, unless an
  // explicit XagentWidget.open({ expanded }) already spent it, and reports the
  // resulting size to the iframe only when the attribute asked to expand.
  // Later opens keep whatever size was last set.
  // Returns whether it opened the panel (false when it was already open); the
  // caller announces that, after any delivery of its own.
  function openPanel() {
    var wasOpen = isOpen;
    // The launcher is the minimize control: an open while the appearance is
    // still loading must not leave it hidden.
    revealLauncher();
    var expandedOnFirstOpen = false;
    if (!initialSizeApplied) {
      initialSizeApplied = true;
      if (readDataExpanded()) {
        expandedOnFirstOpen = true;
        // Refused on a mobile viewport, where isExpanded stays false.
        expandPanel();
      }
    }
    isOpen = true;
    hasOpened = true;
    panel.classList.add('open');
    // The pulse only invites the first open, and the entrance has done its
    // job by now.
    fab.classList.remove('xagent-widget-fab-pulse');
    fab.classList.remove('xagent-widget-fab-enter');
    fab.innerHTML = minimizeIcon;
    fab.setAttribute('aria-label', 'Minimize chat');
    applyScrollLock();
    ensureFrameLoaded();
    deliverInitialMessage();
    if (expandedOnFirstOpen) postExpandState();
    return !wasOpen;
  }

  function closePanel() {
    var wasOpen = isOpen;
    isOpen = false;
    voiceUntil = 0;
    if (iframe.contentWindow) {
      iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_voice_stop' }, host);
    }
    panel.classList.remove('open');
    showClosedIcon();
    fab.setAttribute('aria-label', 'Open chat');
    applyScrollLock();
    if (wasOpen) announceOpenChange();
  }

  // Returns whether it actually expanded -- onChromeMessage uses this to
  // tell the iframe when its optimistic isExpanded guess needs correcting.
  function expandPanel() {
    // The .expanded CSS rule is itself scoped above the mobile breakpoint,
    // so this would already be a visual no-op there -- but isExpanded would
    // still latch true, and nothing rechecks it on a later resize/rotation
    // (see onWindowResize below), so growing past the breakpoint afterward
    // would silently expand the panel with no further click from the user.
    if (isMobileViewport()) return false;
    // Expanding invalidates a drag's frozen startX/startWidth anchors the
    // same way a viewport-width change does (see onWindowResize's own
    // cancelDrag() call) -- a drag can still be active here when the host
    // page's XagentWidget.open({ expanded: true }) arrives mid-drag, or via
    // a second, independent pointer (e.g. one finger holding the handle while
    // another taps this menu item on a touch-capable desktop-width device),
    // since isMobileViewport()/isExpanded already block a *new* drag from
    // starting once expanded. Without this, that drag's very next
    // pointermove would go on setting an inline width, desyncing the
    // panel's rendered width from the .expanded class it now also carries.
    cancelDrag();
    isExpanded = true;
    panel.classList.add('expanded');
    // Let the .expanded rule's own width win -- an inline width from a
    // prior drag would otherwise outrank it by specificity regardless.
    panel.style.width = '';
    return true;
  }

  function collapsePanel() {
    isExpanded = false;
    panel.classList.remove('expanded');
    applyPanelWidth();
  }

  fab.onclick = function () {
    // A host SPA can remove just the panel (leaving container/FAB in place;
    // panelRemovalObserver already covers that -- see its own comment
    // above), which disconnects the observer with no future chance to
    // release a lock a stray later click would otherwise reacquire on a
    // detached panel that nothing will ever clean back up.
    if (torndown) return;
    if (isOpen) {
      closePanel();
    } else {
      if (openPanel()) announceOpenChange();
    }
  };

  container.appendChild(panel);
  container.appendChild(fab);
  document.body.appendChild(container);

  // The owner-set launcher appearance: a widget-key embed reads it from the
  // public endpoint, a session embed is given it with the session, whose
  // exchange runs at load (createSessionController). The legacy token channel
  // keeps the attribute colors and the defaults.
  var appearanceWidgetKey = mode.guest ? scriptTag.getAttribute('data-widget-key') : null;
  if (appearanceWidgetKey) {
    loadLauncherAppearance(appearanceWidgetKey);
  } else if (!mode.guest) {
    holdLauncherForAppearance();
  } else {
    revealLauncher();
  }

  // Armed only after container is actually in the tree: subtree: true is
  // needed because "direct child of body" alone only catches container's
  // own removal -- a host page reaching further in (removing panel from
  // container directly, or wiping a wrapper it added around container)
  // would otherwise mutate a node this observer never inspects, and the
  // callback would simply never fire.
  // documentElement, not body: a host framework that replaces <body> wholesale
  // on navigation (e.g. Turbo Drive, htmx boosted navigation) never mutates
  // the childList of the *old* body node that still holds container -- only
  // <html>'s own childList changes when body itself is swapped out.
  panelRemovalObserver.observe(document.documentElement, { childList: true, subtree: true });

  // Read when a conversation is created (not at load) so a host SPA can still
  // update the attribute before the visitor starts chatting.
  var promptContextWarned = false;
  function readPromptContext() {
    var raw = scriptTag.getAttribute('data-prompt-context');
    if (raw === null) return null;
    var parsed;
    try {
      parsed = JSON.parse(raw);
    } catch (e) {
      parsed = null;
    }
    // Entries are not checked here; the server filter drops undeclared or unusable ones.
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      if (!promptContextWarned) {
        promptContextWarned = true;
        console.warn('Xagent Widget: data-prompt-context must be a JSON object; ignoring it.');
      }
      return null;
    }
    return parsed;
  }

  // Read on the first open (not at load), so a host SPA can still set the
  // attribute before the visitor first opens the chat. Only "true" (trimmed,
  // any case) expands; a missing, empty or "false" value quietly does not.
  // Called once, from the first open only, so it warns at most once.
  function readDataExpanded() {
    var raw = (scriptTag.getAttribute('data-expanded') || '').trim().toLowerCase();
    if (raw === 'true') return true;
    if (raw && raw !== 'false') {
      console.warn('Xagent Widget: data-expanded must be "true" or "false"; ignoring it.');
    }
    return false;
  }

  // Must stay in step with MAX_INITIAL_MESSAGE_LENGTH in widget-parent-message.ts.
  var MAX_INITIAL_MESSAGE_LENGTH = 2000;
  var initialMessageWarned = false;
  function readInitialMessage() {
    var raw = (scriptTag.getAttribute('data-initial-message') || '').trim();
    if (!raw) return null;
    if (raw.length > MAX_INITIAL_MESSAGE_LENGTH) {
      if (!initialMessageWarned) {
        initialMessageWarned = true;
        console.warn('Xagent Widget: data-initial-message exceeds ' + MAX_INITIAL_MESSAGE_LENGTH + ' characters; ignoring it.');
      }
      return null;
    }
    return raw;
  }

  // The iframe loads only on the first open, and the message is delivered once
  // it asks for it: sending on load would start an agent run for every page
  // view, including visitors who never open the chat.
  // The value is host-authored: never fill it from URL parameters or other
  // visitor-controlled input, since in Session mode it runs as a signed turn.
  function deliverInitialMessage() {
    if (torndown || initialMessageDelivered || !initialMessageRequested || !hasOpened || !iframe.contentWindow) return;
    initialMessageRequested = false;
    var value = readInitialMessage();
    if (value === null) return;
    iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'initial_message', value: value }, host);
  }

  // Applies the data-initial-message rules (trimmed, non-empty, at most
  // MAX_INITIAL_MESSAGE_LENGTH) to open()'s message and returns it, or null.
  // Unlike the attribute, every unusable call warns: each one is an explicit
  // request from the host page. Only own properties count, so a `message`
  // inherited from a prototype is ignored. A host getter or Proxy trap that
  // throws is not caught: the exception reaches the caller before anything opens.
  function readOpenMessage(options) {
    if (options === undefined) return null;
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
      console.warn(W_BAD_OPTIONS);
      return null;
    }
    var unknownKeys = Object.keys(options).filter(function (key) {
      return OPEN_OPTION_KEYS.indexOf(key) === -1;
    });
    if (unknownKeys.length) {
      console.warn(W_UNKNOWN_OPTIONS_PREFIX + unknownKeys.join(', ') + '.');
    }
    if (!Object.prototype.hasOwnProperty.call(options, 'message')) return null;
    var raw = options.message;
    if (raw === undefined) return null;
    var value = typeof raw === 'string' ? raw.trim() : '';
    if (!value || value.length > MAX_INITIAL_MESSAGE_LENGTH) {
      // Built here rather than beside the W_* texts at the top: the limit is
      // assigned further down than they are, so it is still undefined there.
      console.warn('Xagent Widget: XagentWidget.open() message must be a non-empty string of at most ' + MAX_INITIAL_MESSAGE_LENGTH + ' characters; opening the chat without sending it.');
      return null;
    }
    return value;
  }

  // One of open()'s boolean options: true or false, or null when it is absent,
  // undefined, or unusable. A non-boolean value warns with the given text; options
  // that are not an object already got W_BAD_OPTIONS from readOpenMessage.
  // Same rules as there: own properties only, and a throwing getter is not caught.
  function readOpenBoolean(options, key, warning) {
    if (options === null || typeof options !== 'object' || Array.isArray(options)) return null;
    if (!Object.prototype.hasOwnProperty.call(options, key)) return null;
    var raw = options[key];
    if (raw === undefined) return null;
    if (typeof raw === 'boolean') return raw;
    console.warn(warning);
    return null;
  }

  // Tells the iframe's menu the panel's actual size. Sent after every size
  // request (the host page's and the menu's own widget_expand/widget_collapse)
  // and in reply to every widget_chrome_ready. Messages to one window arrive
  // in the order they were posted, so the iframe always ends on the panel's
  // last actual size.
  function postExpandState() {
    if (!torndown && iframe.contentWindow) {
      iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_expand_state', expanded: isExpanded }, host);
    }
  }

  // Posted whether or not the panel is still open: the call asked for this
  // message to be sent. Before the iframe's first request there is no listener
  // to post to, so the messages wait for that request. One is posted at a time
  // and its ack brings the next, because the iframe recognizes a repeat only by
  // the last id it accepted. continueConversation is posted only when asked for.
  function deliverOpenMessage() {
    if (torndown || !openMessages.length || !openMessageRequested || !iframe.contentWindow) return;
    iframe.contentWindow.postMessage(openMessages[0], host);
  }

  // XagentWidget.open() for this instance. A usable message permanently spends
  // data-initial-message (marked before openPanel(), whose own delivery attempt
  // must already see it spent) and goes to the iframe once the iframe listens for
  // open messages. It starts a new conversation and replaces every message still
  // waiting for its ack; with continueConversation it is added to the
  // conversation already open and waits behind them instead.
  // A boolean expanded sets the panel size before it opens (false only collapses
  // it), on a first open takes the place of data-expanded, and is then reported
  // to the iframe's menu. All options are read before anything changes. The
  // panel only ever opens here, never closes. In Session mode the message runs as
  // a signed turn. Unlike data-initial-message, which is sent without the
  // visitor doing anything, it may be what the visitor just typed into the
  // host page's own control; it must never be text a third party can set,
  // such as URL parameters.
  function openFromHost(options) {
    if (torndown || !panel.isConnected) return;
    var value = readOpenMessage(options);
    var expandedOption = readOpenBoolean(options, 'expanded', W_BAD_EXPANDED);
    var continueOption = readOpenBoolean(options, 'continueConversation', W_BAD_CONTINUE);
    var voice = readOpenBoolean(options, 'startVoice', 'Xagent Widget: XagentWidget.open() startVoice must be true or false; ignoring it.');
    // Older Safari and Firefox expose the current click but no UserActivation.
    var activated = navigator.userActivation ? navigator.userActivation.isActive
      : window.event && window.event.type === 'click' && window.event.isTrusted;
    voiceUntil = voice && embedVoice && value === null && !document.hidden && activated ? Date.now() + 10000 : 0;
    if (voice) initialMessageDelivered = true;
    if (value !== null) {
      initialMessageDelivered = true;
      openMessageSeq += 1;
      var openMessage = { xagent: true, v: 1, type: 'open_message', id: String(openMessageSeq), value: value };
      if (continueOption) {
        openMessage.continueConversation = true;
        openMessages.push(openMessage);
      } else {
        openMessages = [openMessage];
      }
    }
    if (expandedOption !== null) {
      initialSizeApplied = true;
      if (expandedOption) expandPanel();
      else if (isExpanded) collapsePanel();
    }
    var opened = openPanel();
    if (expandedOption !== null) postExpandState();
    if (value !== null) deliverOpenMessage();
    if (voice && !embedVoice && value === null && panel.classList.contains('xagent-widget-chrome-ready') && iframe.contentWindow) {
      iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_show_chat' }, host);
    }
    deliverVoiceStart();
    // Last, so a listener that calls open() itself delivers its message after
    // this one's, as two sequential calls would.
    if (opened) announceOpenChange();
  }

  // XagentWidget.close() for this instance: closes the panel the way the
  // header's close control does, keeping the conversation and the size.
  function closeFromHost() {
    if (!isOpen) return;
    closePanel();
  }

  // The header's close control lives inside the iframe's React app and has
  // no direct handle to panel/fab, so it signals intent back here over
  // postMessage instead. Named (not inline) so panelRemovalObserver can
  // remove it below, matching every other listener's teardown in this file
  // -- otherwise a host SPA that removes the widget without a full page
  // reload leaves this listener retaining the closure indefinitely.
  function onChromeMessage(event) {
    if (torndown || event.origin !== host || !iframe.contentWindow || event.source !== iframe.contentWindow) return;
    var data = event.data;
    if (!data || data.xagent !== true || data.v !== 1) return;
    if (data.type === 'widget_close') {
      closePanel();
    } else if (data.type === 'widget_voice_ready') {
      voiceReady = true;
      deliverVoiceStart();
    } else if (data.type === 'widget_voice_not_ready') {
      voiceReady = false;
    } else if (data.type === 'widget_chrome_ready') {
      // The child's own close control only exists once its "active" header
      // has actually mounted -- loading/error/expired states render none.
      // Until this arrives (or after it's revoked below), the FAB stays the
      // parent-owned fallback so a stuck child state can never fully trap
      // the visitor behind a full-screen mobile panel with no dismiss action.
      panel.classList.add('xagent-widget-chrome-ready');
      // Each newly mounted menu (first load, an iframe reload, a header
      // remount) starts from its own default, so it gets the current size.
      postExpandState();
    } else if (data.type === 'widget_chrome_not_ready') {
      panel.classList.remove('xagent-widget-chrome-ready');
    } else if (data.type === 'widget_expand') {
      // Correct the iframe's optimistic isExpanded guess when the mobile
      // guard above rejects it -- otherwise the menu keeps reading "Collapse
      // window" with nothing actually expanded, and the visitor's next click
      // (a no-op collapse from the iframe's perspective) needs a second
      // click on an eventual desktop-width resize to actually expand.
      if (!expandPanel()) {
        iframe.contentWindow.postMessage({ xagent: true, v: 1, type: 'widget_expand_rejected' }, host);
      }
      postExpandState();
    } else if (data.type === 'widget_collapse') {
      collapsePanel();
      postExpandState();
    } else if (data.type === 'prompt_context_request') {
      // Only the guest channel filters unsigned values; the signed Session
      // path lands later, so Session mode stays silent.
      if (!mode.guest) return;
      iframe.contentWindow.postMessage(
        { xagent: true, v: 1, type: 'prompt_context', values: readPromptContext() },
        host
      );
    } else if (data.type === 'initial_message_request') {
      initialMessageRequested = true;
      deliverInitialMessage();
    } else if (data.type === 'initial_message_ack') {
      // Only the iframe's own acknowledgement ends delivery: a post made while
      // its listener was down (not ready, reloading) is simply answered again.
      initialMessageDelivered = true;
    } else if (data.type === 'open_message_request') {
      openMessageRequested = true;
      deliverOpenMessage();
    } else if (data.type === 'open_message_ack') {
      // Only the ack for the message last posted clears it: an ack for one a
      // later call already replaced leaves the newer message pending.
      if (openMessages.length && data.id === openMessages[0].id) {
        openMessages.shift();
        deliverOpenMessage();
      }
    }
  }
  function cancelVoiceStart() { voiceUntil = 0; }
  window.addEventListener('pagehide', cancelVoiceStart);
  document.addEventListener('visibilitychange', cancelVoiceStart);
  window.addEventListener('message', onChromeMessage);

  mode.attach(iframe);

  // Registered only once this instance has fully initialized; the teardown
  // below removes it again.
  openTarget = {
    open: openFromHost,
    close: closeFromHost,
    isOpen: function () { return isOpen; },
    isLive: function () { return !torndown && panel.isConnected; }
  };
  xagentOpenTargets().push(openTarget);

  function createGuestMode(scriptTag, host) {
    var token = scriptTag.getAttribute('data-token') || 'default';
    var widgetKey = scriptTag.getAttribute('data-widget-key');
    var guestScope = scriptTag.getAttribute('data-guest-scope');
    var storageKey = 'xagent_guest_id';

    if (!widgetKey && token === 'default') {
      console.error('Xagent Widget: Missing data-widget-key attribute. Re-copy the embed snippet from the agent widget settings.');
      return null;
    }

    if (guestScope !== null) {
      if (!guestScope.trim()) {
        console.error('Xagent Widget: data-guest-scope must be non-empty.');
        return null;
      }
      if (!window.crypto || !window.crypto.subtle || typeof TextEncoder === 'undefined') {
        console.error('Xagent Widget: data-guest-scope requires Web Crypto on a secure host page.');
        return null;
      }
    }

    function getOrCreateGuestId(key) {
      var stored = localStorage.getItem(key);
      if (!stored) {
        stored = 'guest_' + Math.random().toString(36).substring(2, 15) + Math.random().toString(36).substring(2, 15);
        localStorage.setItem(key, stored);
      }
      return stored;
    }

    var attachedIframe = null;
    var guestId = null;
    // False only while a scoped guest id is still being hashed. An open that
    // arrives during that window waits for it instead of failing.
    var guestIdSettled = false;
    var pendingLoad = null;

    function settleGuestId() {
      guestIdSettled = true;
      if (pendingLoad) {
        var onFailed = pendingLoad;
        pendingLoad = null;
        loadGuest(onFailed);
      }
    }

    function loadGuest(onFailed) {
      // Fail closed: without a guest id read at startup there is no
      // per-visitor identity to load the chat with.
      if (torndown || !attachedIframe || !guestId) {
        onFailed();
        return;
      }
      var iframe = attachedIframe;

      function loadIframe(ticket, agentId) {
        // The widget key is deliberately NOT placed in the iframe URL: the ticket
        // is sufficient to authenticate, and keeping the key out of the frame
        // means the embedded widget has no credential to fall back on.
        var url = host + '/widget/chat/' + token + '?guest_id=' + guestId;
        if (agentId) {
          url += '&agent_id=' + encodeURIComponent(agentId);
        }
        if (ticket) {
          url += '&embed_ticket=' + encodeURIComponent(ticket);
        }
        if (embedShowToolCalls) {
          url = appendParam(url, 'process_view', 'tools');
        }
        iframe.src = withTimezone(withVoice(url));
      }

      // Request a short-lived embed ticket from the top-level page. This fetch
      // carries the embedding page's real, browser-enforced Origin header, which
      // the backend validates against allowed_domains before signing the ticket.
      // Fetches inside the iframe carry the iframe's own origin instead, so the
      // ticket is how the validated embedding origin reaches the auth call.
      if (widgetKey) {
        var request;
        try {
          request = fetch(host + '/api/widget/embed-ticket', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ widget_key: widgetKey })
          });
        } catch (err) {
          console.error('Xagent Widget: embed authorization request failed (' + err + ').');
          onFailed();
          return;
        }
        request
          .then(function (res) {
            if (!res.ok) {
              // Fail closed: no ticket means auth would fail, and loading the
              // iframe anyway would let a non-allowlisted embed slip through the
              // direct-visit path. Surface an actionable error instead — 429 is
              // rate limiting (transient, high traffic), distinct from the
              // domain-allowlist / stale-snippet causes behind a 403.
              if (res.status === 429) {
                console.error('Xagent Widget: embed authorization rate-limited (HTTP 429), usually transient under high traffic. Close and reopen the chat to try again.');
              } else {
                console.error('Xagent Widget: embed authorization failed (HTTP ' + res.status + '). Check that this page is in the agent\'s allowed domains and that the embed snippet is current.');
              }
              return null;
            }
            return res.json();
          })
          .then(function (data) {
            if (!data || !data.ticket) {
              onFailed();
              return;
            }
            loadIframe(data.ticket, data.agent_id);
          })
          .catch(function (err) {
            console.error('Xagent Widget: embed authorization request failed (' + err + ').');
            onFailed();
          });
      } else {
        // Deprecated data-token channel (dead server-side); loaded without a ticket.
        loadIframe(null, null);
      }
    }

    return {
      guest: true,
      attach: function (iframe) {
        // Read at script execution, not on first open: an embedding app may
        // bind this id to its signed-in person right before loading the script.
        if (guestScope === null) {
          guestIdSettled = true;
          guestId = getOrCreateGuestId(storageKey);
          attachedIframe = iframe;
          return;
        }

        // Keep the host's scope out of storage and requests. If it cannot be
        // resolved, leave the iframe unloaded rather than reuse a shared guest.
        attachedIframe = iframe;
        window.crypto.subtle.digest('SHA-256', new TextEncoder().encode(guestScope))
          .then(function (digest) {
            if (torndown || !iframe.isConnected) return;
            var hex = Array.from(new Uint8Array(digest), function (byte) {
              return byte.toString(16).padStart(2, '0');
            }).join('');
            guestId = getOrCreateGuestId(storageKey + ':' + hex);
          })
          .catch(function () {
            console.error('Xagent Widget: could not initialize data-guest-scope. Check that local storage is available.');
          })
          .then(settleGuestId);
      },
      load: function (onFailed) {
        if (!guestIdSettled) {
          pendingLoad = onFailed;
          return;
        }
        loadGuest(onFailed);
      }
    };
  }

  function xagentSessionRegistry() {
    if (!window.__xagentWidgetGrants) {
      window.__xagentWidgetGrants = {};
    }
    return window.__xagentWidgetGrants;
  }

  // 32-bit FNV-1a: a fast, dependency-free, synchronous string digest. This is
  // NOT a security boundary (no crypto guarantees) -- it only exists so the
  // dedupe registry never stores the grant plaintext itself, so that a
  // third-party script scraping window.__xagentWidgetGrants can't recover the
  // grant the way it could if the raw string were used as the key.
  function hashGrant(text) {
    var hash = 0x811c9dc5;
    for (var i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return 'g' + hash.toString(16);
  }

  function logSession(level, text, code, status, reason) {
    var suffix = status ? ' (HTTP ' + status + ')' : '';
    var diagnostic = reason ? code + '/' + reason : code;
    console[level]('Xagent Widget: ' + text + ' [' + diagnostic + ']' + suffix + '.');
  }

  function createSessionMode(scriptTag, host) {
    var grant = scriptTag.getAttribute('data-encrypted-context') || '';
    // Remove the credential before every possible exit. Conflict and duplicate
    // embeds are fail-closed too, but must not leave the raw grant in the DOM.
    scriptTag.removeAttribute('data-encrypted-context');

    // Fail closed before any network call, and render nothing at all: these are
    // integration mistakes on the embedding page, mirroring the missing
    // data-widget-key precedent. Never fall back to guest mode.
    if (!grant.trim()) {
      logSession('error', 'chat unavailable, the grant attribute is empty', 'grant_malformed');
      return null;
    }
    if (scriptTag.hasAttribute('data-widget-key') || scriptTag.hasAttribute('data-token')) {
      logSession('error', 'chat unavailable, remove the legacy widget attribute', 'attribute_conflict');
      return null;
    }

    var registry = xagentSessionRegistry();
    var registryKey = hashGrant(grant);
    if (registry[registryKey]) {
      logSession('warn', 'this grant is single-use; mint a fresh grant before remounting the widget', 'duplicate_init');
      return null;
    }
    registry[registryKey] = true;

    return createSessionController(grant, host);
  }

  function createSessionController(grant, host) {
    var state = {
      grant: grant,
      iframe: null,
      ready: false,
      session: null,
      reconnectToken: null,
      terminalCode: null,
      recoverableCode: null,
      exchangeRetry: createRetryLineage(),
      reconnectRetry: null,
      detached: false,
      frameLoadStarted: false,
      observer: null,
      inflight: { exchange: null, reconnect: null },
      recoveryFlight: null,
      restorePending: false,
      frozenInflight: { exchange: null, reconnect: null },
      frozenRecoveryFlight: null,
      rapidRecoveries: 0,
      deliverySequence: 0,
      awaitedDeliveryId: null,
      invalidatedDeliveryId: null,
      stableDeliveryId: null,
      stabilityTimer: null,
      wake: createSessionWake()
    };

    function attach(iframe) {
      state.iframe = iframe;
      window.addEventListener('message', onMessage);
      window.addEventListener('pageshow', onPageShow);
      window.addEventListener('pagehide', onPageHide);
      window.addEventListener('online', onOnline);
      document.addEventListener('visibilitychange', onVisibilityChange);
      state.observer = new MutationObserver(onDomMutation);
      // documentElement, not body: see panelRemovalObserver's identical
      // reasoning above -- a full <body> replacement never mutates the old
      // body's own childList.
      state.observer.observe(document.documentElement, { childList: true, subtree: true });
      runLoadFlow();
    }

    function runLoadFlow() {
      return exchange();
    }

    function runRecoveryFlow(isResume) {
      if (state.terminalCode) {
        flush();
        return Promise.resolve();
      }
      // Join the existing parent owner before touching the rapid-recovery
      // circuit: iframe close/error bursts do not consume logical attempts.
      if (state.recoveryFlight) return state.recoveryFlight;
      var initialExchange = !state.session && inflightPromise('exchange');
      if (initialExchange) return initialExchange;
      if (!isResume) {
        invalidateStability();
        if (state.rapidRecoveries >= 3) {
          recordFailure('network_unavailable');
          return Promise.resolve();
        }
        state.rapidRecoveries += 1;
      }
      var recovery = isNonBlankString(state.reconnectToken) ? reconnect() : exchange();
      var recoveryFlight;
      recoveryFlight = Promise.resolve(recovery).then(function () {
        if (state.recoveryFlight === recoveryFlight) state.recoveryFlight = null;
      }, function () {
        if (state.recoveryFlight === recoveryFlight) state.recoveryFlight = null;
      });
      state.recoveryFlight = recoveryFlight;
      return recoveryFlight;
    }

    function onDomMutation() {
      if (state.iframe && !state.iframe.isConnected) detach();
    }

    function detach() {
      if (state.detached) return;
      state.detached = true;
      invalidateStability();
      cancelInflight('exchange');
      cancelInflight('reconnect');
      window.removeEventListener('message', onMessage);
      window.removeEventListener('pageshow', onPageShow);
      window.removeEventListener('pagehide', onPageHide);
      window.removeEventListener('online', onOnline);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (state.observer) state.observer.disconnect();
      state.observer = null;
      state.iframe = null;
      state.ready = false;
    }

    // A page that becomes visible again or a network that comes back online
    // retries a waiting transport failure now instead of waiting out a
    // back-off of up to five minutes.
    function onOnline() {
      state.wake.fire();
    }

    function onVisibilityChange() {
      if (document.visibilityState === 'visible') state.wake.fire();
    }

    // Called on the first open. The exchange already ran at load (the grant
    // expires within minutes), so this only navigates the iframe and wakes an
    // exchange that is waiting out a transport back-off. A recovery counted
    // before the first open (a bfcache restore re-running the exchange) never
    // had a connection that could prove stability, so it must not use up the
    // rapid-recovery budget of the first connection.
    function load() {
      if (state.detached || !state.iframe) return;
      state.frameLoadStarted = true;
      state.rapidRecoveries = 0;
      state.iframe.src = withTimezone(withVoice(host + '/widget/chat/session'));
      state.wake.fire();
    }

    // Capture exactly which operations the browser freezes. A later pageshow
    // may cancel those operations, but must not cancel recovery started by an
    // earlier pageshow for the same navigation.
    function onPageHide(event) {
      if (!event.persisted || state.detached) return;
      invalidateStability();
      state.restorePending = true;
      state.frozenInflight.exchange = state.inflight.exchange;
      state.frozenInflight.reconnect = state.inflight.reconnect;
      state.frozenRecoveryFlight = state.recoveryFlight;
    }

    // Scripts do not re-run on a bfcache restore. Consume each persisted
    // pagehide once, retire only work frozen by that transition, and keep a
    // confirmed session instead of speculatively replaying its rotate-on-use
    // reconnect credential while it is still fresh, or while no iframe has
    // been loaded yet to use it (the first ready refreshes it then).
    function onPageShow(event) {
      if (!event.persisted) return;
      if (state.detached) return;
      if (!state.restorePending) return;
      state.restorePending = false;
      var frozenExchange = state.frozenInflight.exchange;
      var frozenReconnect = state.frozenInflight.reconnect;
      var frozenRecoveryFlight = state.frozenRecoveryFlight;
      state.frozenInflight.exchange = null;
      state.frozenInflight.reconnect = null;
      state.frozenRecoveryFlight = null;
      if (state.terminalCode) return;
      cancelInflightIfCurrent('exchange', frozenExchange);
      cancelInflightIfCurrent('reconnect', frozenReconnect);
      if (state.recoveryFlight === frozenRecoveryFlight) state.recoveryFlight = null;
      state.recoverableCode = null;
      if (state.session &&
          (!state.frameLoadStarted || !isStale(state.session.session_token_expires_at))) {
        // A persisted restore reuses the token lineage but starts a new
        // parent/iframe delivery epoch; the pagehide-invalidated ID cannot
        // establish post-restore stability.
        state.session.session_delivery_id = mintDeliveryId();
        flush();
        return;
      }
      runRecoveryFlow(Boolean(frozenRecoveryFlight));
    }

    function onMessage(event) {
      if (state.detached || !state.iframe || event.source !== state.iframe.contentWindow) return;
      if (event.origin !== host) return;
      var data = event.data;
      if (!data || data.xagent !== true || data.v !== 1) return;

      if (data.type === 'ready') {
        state.ready = true;
        flush();
      } else if (data.type === 'reconnect_request') {
        runRecoveryFlow();
      } else if (data.type === 'session_connection_open') {
        if (!isNonBlankString(data.session_delivery_id)) return;
        beginStability(data.session_delivery_id);
      } else if (data.type === 'session_connection_closed') {
        if (data.session_delivery_id === state.awaitedDeliveryId) invalidateStability();
      }
    }

    function send(message) {
      var iframe = state.iframe;
      if (state.detached || !iframe || !iframe.isConnected || !iframe.contentWindow) {
        detach();
        return;
      }
      message.xagent = true;
      message.v = 1;
      iframe.contentWindow.postMessage(message, host);
    }

    function isStale(expiresAt) {
      var at = Date.parse(expiresAt);
      if (isNaN(at)) return true;
      return at - Date.now() < SESSION_REFRESH_THRESHOLD_MS;
    }

    // Level-triggered: every ready re-sends whatever the current state is, and
    // only the latest state is ever sent. Replaying an older session_update
    // would hand the iframe an already-rotated token.
    function flush() {
      if (!state.ready) return;
      if (state.terminalCode) {
        send({ type: 'session_terminal', code: state.terminalCode });
        return;
      }
      if (state.recoverableCode) {
        send({ type: 'session_degraded', code: state.recoverableCode });
        return;
      }
      if (!state.session) return;
      // Rule 3: refresh before any use of the token, including handing it over.
      if (isStale(state.session.session_token_expires_at)) {
        runRecoveryFlow();
        return;
      }
      var deliveryId = state.session.session_delivery_id;
      if (deliveryId !== state.stableDeliveryId && deliveryId !== state.invalidatedDeliveryId) {
        state.awaitedDeliveryId = deliveryId;
      }
      var update = {
        type: 'session_update',
        session_delivery_id: deliveryId,
        session_token: state.session.session_token,
        session_token_expires_at: state.session.session_token_expires_at,
        absolute_expires_at: state.session.absolute_expires_at,
        agent: state.session.agent
      };
      // Forwarded untouched; the iframe validates it and treats anything
      // malformed as "no capabilities".
      if (state.session.capabilities) update.capabilities = state.session.capabilities;
      send(update);
    }

    function isRecord(value) {
      return value !== null && typeof value === 'object' && !Array.isArray(value);
    }

    function isNonBlankString(value) {
      return typeof value === 'string' && value.trim().length > 0;
    }

    function isTimestamp(value) {
      return isNonBlankString(value) && !isNaN(Date.parse(value));
    }

    function parseSessionPayload(data) {
      if (!isRecord(data) ||
          !isNonBlankString(data.session_token) ||
          !isTimestamp(data.session_token_expires_at) ||
          !isNonBlankString(data.reconnect_token) ||
          !isRecord(data.session) ||
          !isTimestamp(data.session.absolute_expires_at) ||
          !isRecord(data.session.agent)) {
        return null;
      }
      var session = {
        session_token: data.session_token,
        session_token_expires_at: data.session_token_expires_at,
        absolute_expires_at: data.session.absolute_expires_at,
        agent: data.session.agent
      };
      if (isRecord(data.session.capabilities)) session.capabilities = data.session.capabilities;
      return {
        session: session,
        reconnectToken: data.reconnect_token
      };
    }

    function applySession(payload) {
      var reconnectTokenChanged = payload.reconnectToken !== state.reconnectToken;
      state.session = payload.session;
      state.session.session_delivery_id = mintDeliveryId();
      state.awaitedDeliveryId = null;
      state.reconnectToken = payload.reconnectToken;
      if (reconnectTokenChanged) state.reconnectRetry = null;
      state.recoverableCode = null;
    }

    function mintDeliveryId() {
      state.deliverySequence += 1;
      return 'widget-delivery-' + Date.now().toString(36) + '-' + state.deliverySequence;
    }

    function invalidateStability() {
      if (state.stabilityTimer) {
        clearTimeout(state.stabilityTimer);
        state.stabilityTimer = null;
      }
      if (state.awaitedDeliveryId) {
        state.invalidatedDeliveryId = state.awaitedDeliveryId;
        state.awaitedDeliveryId = null;
      }
    }

    function beginStability(deliveryId) {
      if (deliveryId !== state.awaitedDeliveryId || deliveryId === state.invalidatedDeliveryId) return;
      if (state.stabilityTimer || state.stableDeliveryId === deliveryId) return;
      var timer = setTimeout(function () {
        if (state.stabilityTimer !== timer || state.awaitedDeliveryId !== deliveryId) return;
        state.stabilityTimer = null;
        state.awaitedDeliveryId = null;
        state.stableDeliveryId = deliveryId;
        state.rapidRecoveries = 0;
      }, SESSION_STABLE_CONNECTION_MS);
      state.stabilityTimer = timer;
    }

    function reconnectRetryLineage(reconnectToken) {
      var current = state.reconnectRetry;
      if (!current || current.reconnectToken !== reconnectToken) {
        current = {
          reconnectToken: reconnectToken,
          lineage: createRetryLineage()
        };
        state.reconnectRetry = current;
      }
      return current.lineage;
    }

    function recordRetry(code) {
      if (state.terminalCode) return;
      state.recoverableCode = code;
      logSession('warn', 'session recovery is retrying', code);
      flush();
    }

    function recordFailure(code, status, reason) {
      if (state.terminalCode) return;
      state.terminalCode = code;
      state.recoverableCode = null;
      logSession('error', 'chat unavailable', code, status, reason);
      flush();
    }

    function classifySessionFailure(result) {
      var envelope = sessionErrorEnvelope(result);
      if (isKnownSessionErrorCode(envelope.code)) return envelope;
      // A 5xx without a known code never gets here: withRetry keeps retrying it.
      return { code: 'unexpected_error', reason: null };
    }

    function handleResult(result, phase) {
      var payload = result.ok ? parseSessionPayload(result.data) : null;
      var isSuccess = payload !== null;
      if (isSuccess) {
        if (phase === 'reconnect' && isStale(payload.session.session_token_expires_at)) {
          recordFailure('unexpected_error', result.status);
          return;
        }
        applySession(payload);
        // The agent's appearance (validated again by applyLauncherAppearance)
        // styles the launcher; each reconnect replaces it with the owner's
        // latest, fields the owner cleared included. The server leaves the
        // key out when the owner set nothing, which is the default look.
        var appearance = payload.session.agent.appearance;
        receiveLauncherAppearance(isRecord(appearance) ? appearance : {});
        flush();
        return;
      }

      var failure = classifySessionFailure(result);
      recordFailure(failure.code, result.status, failure.reason);
      receiveLauncherAppearance(null);
    }

    function postJson(url, body, timeoutMs, operationSignal) {
      if (operationSignal.aborted) return Promise.reject(sessionAbortError());
      var controller = new AbortController();
      var timer;
      var timeout = new Promise(function (_resolve, reject) {
        timer = setTimeout(function () {
          controller.abort();
          reject(new DOMException('session request deadline exceeded', 'AbortError'));
        }, timeoutMs);
      });
      var onOperationAbort;
      var superseded = new Promise(function (_resolve, reject) {
        onOperationAbort = function () {
          controller.abort();
          reject(sessionAbortError());
        };
        operationSignal.addEventListener('abort', onOperationAbort, { once: true });
      });

      function cleanup() {
        clearTimeout(timer);
        operationSignal.removeEventListener('abort', onOperationAbort);
      }

      var request;
      try {
        request = fetch(url, {
          method: 'POST',
          credentials: 'omit',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal: controller.signal
        });
      } catch (error) {
        cleanup();
        return Promise.reject(error);
      }
      request = request.then(function (res) {
        return res.json().catch(function (error) {
          // A complete non-JSON response is a protocol error handled from its
          // HTTP status. Body-stream failures and aborts remain transport
          // failures so withRetry can apply the transport back-off.
          if (error && error.name === 'SyntaxError') return null;
          throw error;
        }).then(function (data) {
          return {
            ok: res.ok,
            status: res.status,
            data: data,
            retryAfter: res.headers.get('Retry-After')
          };
        });
      });
      return Promise.race([request, timeout, superseded]).then(function (result) {
        cleanup();
        return result;
      }, function (err) {
        cleanup();
        throw err;
      });
    }

    function singleFlight(key, makePromise) {
      var current = state.inflight[key];
      if (current) return current.promise;

      var operation = { controller: new AbortController(), promise: null };
      state.inflight[key] = operation;
      var result;
      try {
        result = makePromise(operation.controller.signal);
      } catch (error) {
        result = Promise.reject(error);
      }
      operation.promise = Promise.resolve(result).then(function () {
        if (state.inflight[key] === operation) state.inflight[key] = null;
      }, function () {
        if (state.inflight[key] === operation) state.inflight[key] = null;
      });
      return operation.promise;
    }

    function inflightPromise(key) {
      var operation = state.inflight[key];
      return operation && operation.promise;
    }

    function cancelInflight(key) {
      var operation = state.inflight[key];
      if (!operation) return;
      state.inflight[key] = null;
      operation.controller.abort();
    }

    function cancelInflightIfCurrent(key, operation) {
      if (!operation || state.inflight[key] !== operation) return;
      cancelInflight(key);
    }

    // Exchange and reconnect differ only in endpoint/body/lineage; both keep
    // retry publication fenced by the operation signal.
    function requestSessionWithRetry(url, body, retryLineage, signal) {
      return withRetry(function (timeoutMs) {
        return postJson(url, body, timeoutMs, signal);
      }, SESSION_RETRY_POLICY, signal, function (code) {
        if (!signal.aborted) recordRetry(code);
      }, retryLineage, state.wake);
    }

    function exchange() {
      return singleFlight('exchange', function (signal) {
        return requestSessionWithRetry(
          host + '/v1/external/chat/sessions',
          { encrypted_context: state.grant },
          state.exchangeRetry,
          signal
        ).then(function (result) {
          handleResult(result, 'exchange');
        }, function () {
          if (!signal.aborted) recordFailure('network_unavailable');
        });
      });
    }

    function reconnect() {
      if (state.terminalCode) {
        flush();
        return Promise.resolve();
      }
      if (state.recoverableCode) {
        return inflightPromise('reconnect') || inflightPromise('exchange') || Promise.resolve();
      }
      var reconnectToken = state.reconnectToken;
      // Defense in depth: every internal reconnect caller must revalidate the
      // rotate-on-use credential immediately before constructing the request.
      if (!isNonBlankString(reconnectToken)) {
        recordFailure('reconnect_invalid');
        return Promise.resolve();
      }
      return singleFlight('reconnect', function (signal) {
        var body = { reconnect_token: reconnectToken };
        body.encrypted_context = state.grant;
        var retryLineage = reconnectRetryLineage(reconnectToken);
        return requestSessionWithRetry(
          host + '/v1/external/chat/sessions/reconnect',
          body,
          retryLineage,
          signal
        ).then(function (result) {
          handleResult(result, 'reconnect');
        }, function () {
          if (!signal.aborted) recordFailure('network_unavailable');
        });
      });
    }

    return { attach: attach, load: load };
  }
})();
