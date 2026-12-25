# Open the web chat in voice mode

Call `XagentWidget.open({ startVoice: true })` directly from the click handler
of a clearly labelled microphone button. Keep the ordinary chat button wired
to `XagentWidget.open()`. Both calls open the same widget and keep the current
conversation.

## Try it on an embed page

Use a secure page on an allowed domain. Replace the script URL and widget key
with those from a test agent's embed snippet. To test a Session embed, use
the existing server-rendered script tag with its fresh encrypted context in
place of the Guest tag. Enable voice on the agent or Session grant and check
that the deployment offers speech recognition and synthesis.

```html
<!doctype html>
<html lang="en">
  <title>Chat controls</title>
  <body>
    <button id="type">Type a question</button>
    <button id="speak">Start voice conversation</button>
    <button id="close">Close chat</button>

    <script src="https://chat.example/widget.js"
            data-widget-key="YOUR_TEST_WIDGET_KEY"
            data-hide-launcher="true"></script>
    <script>
      document.getElementById("type").onclick = () => XagentWidget.open()
      document.getElementById("speak").onclick = () =>
        XagentWidget.open({ startVoice: true })
      document.getElementById("close").onclick = () => XagentWidget.close()
    </script>
  </body>
</html>
```

The user may need to allow microphone access. Wait for **Listening** before
speaking. The chat sends spoken questions automatically and reads replies
aloud. Use **End** to switch to typing. Closing the panel also ends capture.

## Behaviour

- Pass a boolean. A valid `message` takes precedence over `startVoice` and
  keeps its normal `continueConversation` behaviour. A voice request skips
  the page's default `data-initial-message`. The `expanded` option still works.
- The host checks for active user interaction. Call the API before awaiting
  network work. A page load or a timer is not a supported voice trigger.
- The first click can wait up to ten seconds for the chat to be ready.
  Hiding the tab or closing the panel cancels the pending request.
  A busy chat does not queue a call for later.
- The host page's microphone policy, the visitor's browser permission and
  the server's voice settings still apply. Keep `data-voice="false"` on
  any page where microphone access should stay off.
- When voice is unavailable or permission is denied, the text composer
  stays available. A stalled automatic start returns to typing after
  30 seconds. The user can still try the chat's own voice button.

## Web QA

Run these checks with the embedding site and chat on different origins,
using both a Guest and a Session embed.

1. Start with a fresh browser permission state. Click **Type a question**.
   Verify that no microphone prompt appears and that typing works.
2. Reload. Click **Start voice conversation** once and grant access.
   Ask a test question and verify one message, one spoken reply and a
   return to listening. Repeat the click during the call and check that
   there is still only one active recognition socket.
3. Close using the host button. Verify that the browser's capture indicator
   clears. Reopen with the text button and check that the conversation is
   still present and the microphone stays off. Repeat with the header close.
4. Deny permission on a fresh attempt. Type a question without dismissing
   a voice error. Repeat with microphone delegation disabled on the embed.
5. Throttle loading and close before the chat appears. Restore network speed
   and open for typing. Verify that the earlier click never starts a call.
