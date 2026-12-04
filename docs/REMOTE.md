# Using the detector remotely (Tailscale)

The detector runs on this PC as a systemd user service and is reachable only from your own devices through
Tailscale: nothing is opened to the internet, no router change is needed.

## How it is set up

- `deploy/aidetect.service` (installed in `~/.config/systemd/user/`) runs
  `python -m detector.server --host 127.0.0.1 --port 8642 --preload` with the shipped bundle (`bundle/`). It
  restarts on failure and keeps the reader models loaded (about 10.5 GB of GPU memory while it runs).
- The server listens on 127.0.0.1 only. Tailscale Serve puts it on your tailnet at
  `https://<pc name>.<tailnet>.ts.net` with a certificate, and adds the `Tailscale-User-Login` header of whoever
  makes the request (dropping any copy a client sends).
- With `AIDETECTOR_TAILSCALE_USERS` set in `~/.config/aidetect/env`, the server answers only requests carrying one
  of those Tailscale logins (Tailscale Serve connects from 127.0.0.1, so a local address proves nothing: on the PC,
  use the same Tailscale address or the CLI). Requests through Tailscale Funnel (the public internet) are always
  refused, and texts over 60,000 characters get HTTP 413.

## One-time setup (needs sudo, on the PC)

```bash
sudo pacman -S tailscale
sudo systemctl enable --now tailscaled
sudo tailscale up --operator=$USER          # prints a login link: open it and sign in
tailscale serve --bg 8642                   # may print a link to enable HTTPS certificates for your tailnet first
echo "AIDETECTOR_TAILSCALE_USERS=$(tailscale status --json | python3 -c \
  'import json,sys; s=json.load(sys.stdin); print(s["User"][str(s["Self"]["UserID"])]["LoginName"])')" \
  > ~/.config/aidetect/env
systemctl --user restart aidetect
tailscale serve status                      # shows the https://... address
```

Optional: `sudo loginctl enable-linger $USER` keeps the service running after a reboot before you log in (without
it, it starts when you log in).

## On your phone or laptop

Install the Tailscale app, sign in with the same account, and open the `https://...ts.net` address from
`tailscale serve status`. Paste a text, choose the writing type, and press Analyse.

## Day to day

```bash
systemctl --user status aidetect            # running?
journalctl --user -u aidetect -n 50         # logs
systemctl --user restart aidetect           # after replacing bundle/
systemctl --user disable --now aidetect     # stop it and free the GPU memory
tailscale serve reset                       # take it off the tailnet
```

No detector is proof of AI use; the page says so with every result.
