"""The icon in the macOS menu bar, through the system's own status item (AppKit, by PyObjC).

A template image, so the menu bar colours it for light and dark itself; fading is the image's opacity.
"""

from __future__ import annotations

import objc
from AppKit import (NSApplication, NSApplicationActivationPolicyAccessory, NSImage, NSMenu, NSMenuItem, NSPasteboard,
                    NSPasteboardTypeString, NSStatusBar, NSVariableStatusItemLength)
from Foundation import NSData, NSObject, NSTimer

from . import mark
from .menu import Menu

POINTS = 18  # the menu bar's icons are 18 points high; drawn at twice that for Retina screens
EVERY_S = 3.0
KEPT_UNDER = "Fjotur"  # never changed: the place its owner gave the icon is kept by this name


def _image(faded: bool):
    data = mark.png(POINTS * 2, opacity=mark.FADED_OPACITY if faded else 1.0)
    image = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(data, len(data)))
    image.setSize_((POINTS, POINTS))
    image.setTemplate_(True)
    return image


class _Target(NSObject):
    """Where AppKit sends the timer's ticks, the menu's opening and each choice."""

    def initWithShelf_(self, shelf):
        self = objc.super(_Target, self).init()
        if self is not None:
            self.shelf = shelf
        return self

    def tick_(self, timer):
        self.shelf.refresh()

    def menuWillOpen_(self, menu):
        self.shelf.refresh()

    def choose_(self, item):
        self.shelf.menu.choose(item.representedObject())
        self.shelf.refresh()


class MenuBar:
    def __init__(self):
        self.menu: Menu | None = None
        self._images = {False: None, True: None}
        self._last = None

    def run(self, menu: Menu) -> None:
        self.menu = menu
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # no Dock icon, no app menu
        self._item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        # macOS puts a new item at the left end of its row, which on a full bar lies behind the camera's notch. With a name
        # the system keeps the place its owner drags it to (Command and drag), and gives it that one the next time.
        self._item.setAutosaveName_(KEPT_UNDER)
        self._target = _Target.alloc().initWithShelf_(self)
        self._menu = NSMenu.alloc().init()
        self._menu.setAutoenablesItems_(False)
        self._menu.setDelegate_(self._target)
        self._item.setMenu_(self._menu)
        self.refresh()
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(EVERY_S, self._target, "tick:", None, True)
        app.run()

    def refresh(self) -> None:
        shown = self.menu.shown()
        if self._images[shown.faded] is None:
            self._images[shown.faded] = _image(shown.faded)
        self._item.button().setImage_(self._images[shown.faded])
        self._item.button().setToolTip_(f"Fjotur · {shown.line}")
        if shown.items == self._last:
            return
        self._last = shown.items
        self._menu.removeAllItems()
        for each in shown.items:
            if not each.label:
                self._menu.addItem_(NSMenuItem.separatorItem())
                continue
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(each.label, "choose:" if each.key else None, "")
            if each.key:
                item.setTarget_(self._target)
                item.setRepresentedObject_(each.key)
            item.setEnabled_(each.key is not None)
            self._menu.addItem_(item)

    def copy(self, text: str) -> None:
        board = NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(text, NSPasteboardTypeString)

    def quit(self) -> None:
        NSApplication.sharedApplication().terminate_(None)


def preferred_languages() -> list[str]:
    from ..languages import macos

    return macos()
