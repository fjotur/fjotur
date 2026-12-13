"""The small icon beside the host: in the menu bar on macOS, in the notification area on Windows.

It is a way in, not a second interface: one line of how this machine stands, then opening the page, copying the API
address (on the driver), pausing or resuming lending, and quitting the icon (the host goes on). It reads what the host
writes and does what the host already offers; it decides nothing itself. What it shows and does is ``menu``; drawing
it on a system is one implementation of ``menu.Shelf`` each (``macos``, ``windows``).
"""
