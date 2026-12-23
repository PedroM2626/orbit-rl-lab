"""Super Mario Sunshine in an own, hidden Dolphin: buttons in, read-only memory out.

The program starts its own Dolphin with a profile of its own under runs/ and a virtual controller that only this
machine can reach (DSU, as the Galaxy tools). It never writes to the game's memory and never touches the owner's
profile: a save file of the game is copied from it once. States, screenshots and recordings stay under runs/.

  python tools/sunshine_live.py play runs/sunshine "start 2; wait 1; a 0.1; shot" [--state NAME] [--save NAME]

`play` holds buttons for seconds of the game's time: `a b x y z l r start` with a stick such as `up`, `down+left` or
`0.5,-0.3`. `shot` writes a picture and `wait N` holds nothing.
"""
import argparse
import configparser
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "local_assets/smg_rl/src")]
from smg_rl.dsu import packet, port_info, valid_request  # noqa: E402

GAME = b"GMSP01"
DOLPHIN = Path("D:/emuladores/Dolphin-x64/Dolphin.exe")
ROM = ROOT / "roms/Super Mario Sunshine (Europe) (En,Fr,De,Es,It).rvz"
STICK = dict(up=(0, 1), down=(0, -1), left=(-1, 0), right=(1, 0))
# The virtual controller's button behind every button of the GameCube one and every command of the emulator.
# Bytes 24 to 33: the cross (left, down, right, up), square, cross, circle, triangle, R1, L1.
PRESSED = dict(load=25, save=27, y=28, b=29, a=30, x=31, r=32, l=33)
COMMANDS = dict(pause=(16, 1), shot=(16, 2), frame=(16, 4), start=(16, 8), z=(18, 1))


class Pad:
    """The controller: a DSU server on the loopback address."""

    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.settimeout(0.003)
        self.port = self.socket.getsockname()[1]
        self.held, self.stick, self.clients, self.count = frozenset(), (0., 0.), {}, 0
        self.running = True
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def set(self, held=(), stick=(0., 0.)):
        self.held, self.stick = frozenset(held), tuple(stick)

    def report(self):
        data = bytearray(80)
        data[:12] = port_info()
        data[11] = 1
        struct.pack_into("<I", data, 12, self.count)
        x, y = (max(0, min(255, round(128 + 127 * v))) for v in self.stick)
        data[20:24] = bytes([x, y, 128, 128])
        for name in self.held:
            if name in PRESSED:
                data[PRESSED[name]] = 255
            else:
                at, bit = COMMANDS[name]
                data[at] |= bit
        struct.pack_into("<Q", data, 48, time.monotonic_ns() // 1000)
        return bytes(data)

    def serve(self):
        due = 0
        while self.running:
            try:
                request, peer = self.socket.recvfrom(256)
                kind = struct.unpack_from("<I", request, 16)[0] if valid_request(request) else None
                if kind == 0x100000:
                    self.socket.sendto(packet(kind, struct.pack("<H2x", 1001)), peer)
                elif kind == 0x100001:
                    for index in range(4):
                        self.socket.sendto(packet(kind, port_info(index)), peer)
                elif kind == 0x100002 and (peer in self.clients or len(self.clients) < 8):
                    self.clients[peer] = time.monotonic()
            except socket.timeout:
                pass
            except OSError:
                if not self.running:
                    return
            now = time.monotonic()
            if now >= due:
                self.count = self.count + 1 & 0xFFFFFFFF
                data = packet(0x100002, self.report())
                for peer in [p for p, seen in self.clients.items() if now - seen < 10]:
                    try:
                        self.socket.sendto(data, peer)
                    except OSError:
                        pass
                due = now + 0.003

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
        self.socket.close()


class Region(ct.Structure):
    _fields_ = [("base", ct.c_void_p), ("allocation", ct.c_void_p), ("allocation_protect", wt.DWORD),
                ("partition", wt.WORD), ("size", ct.c_size_t), ("state", wt.DWORD), ("protect", wt.DWORD),
                ("kind", wt.DWORD)]


class Memory:
    """The 24 MB of the console, read-only."""

    def __init__(self, pid):
        api = self.api = ct.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.restype = wt.HANDLE
        api.VirtualQueryEx.argtypes = [wt.HANDLE, ct.c_void_p, ct.POINTER(Region), ct.c_size_t]
        api.VirtualQueryEx.restype = ct.c_size_t
        api.ReadProcessMemory.argtypes = [wt.HANDLE, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
        api.CloseHandle.argtypes = [wt.HANDLE]
        self.handle = api.OpenProcess(0x0400 | 0x0010, False, pid)  # query and read only
        self.base = None
        address, region = 0, Region()
        while api.VirtualQueryEx(self.handle, address, ct.byref(region), ct.sizeof(region)):
            if region.state == 0x1000 and not region.protect & 0x101 and region.size >= 0x1800000:
                if self.host(region.base, 6) == GAME:
                    self.base = region.base
                    break
            address = (region.base or 0) + region.size
        if self.base is None:
            self.close()
            raise OSError("the game's memory is not there yet")

    def host(self, address, size):
        data, got = ct.create_string_buffer(size), ct.c_size_t()
        done = self.api.ReadProcessMemory(self.handle, address, data, size, ct.byref(got))
        return data.raw if done and got.value == size else b""

    def read(self, address, size):
        assert 0x80000000 <= address and address + size <= 0x81800000, hex(address)
        data = self.host(self.base + address - 0x80000000, size)
        if len(data) != size:
            raise OSError(f"cannot read {address:#x}")
        return data

    def unpack(self, fmt, address):
        return struct.unpack(">" + fmt, self.read(address, struct.calcsize(">" + fmt)))

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def ini(path, sections):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read(path, encoding="utf-8")
    for name, values in sections.items():
        if name not in parser:
            parser[name] = {}
        parser[name].update({k: str(v) for k, v in values.items()})
    with path.open("w", encoding="utf-8") as stream:
        parser.write(stream)


def profile(folder, port):
    """An own profile with this controller and a copy of the owner's save file."""
    config = folder / "Config"
    config.mkdir(parents=True, exist_ok=True)
    card = folder / "GC/EUR/Card A"
    card.mkdir(parents=True, exist_ok=True)
    for save in (Path(os.environ["APPDATA"]) / "Dolphin Emulator/GC/EUR/Card A").glob("*GMSP*.gci"):
        if not (card / save.name).exists():
            shutil.copy2(save, card / save.name)
    ini(config / "Dolphin.ini", {
        "Input": dict(BackgroundInput=True),
        "General": dict(HotkeysRequireFocus=False, UseDiscordPresence=False),
        "Interface": dict(ConfirmStop=False, PauseOnFocusLost=False, OnScreenDisplayMessages=False,
                          UsePanicHandlers=False),
        "Display": dict(Fullscreen=False, RenderToMain=False, RenderWindowWidth=640, RenderWindowHeight=480),
        "Core": dict(EmulationSpeed="1.0", EnableCheats=False, SIDevice0=6, SlotA=8, SlotB=255, SkipIPL=True,
                     SelectedLanguage=0),
        "Analytics": dict(Enabled=False, PermissionAsked=True),
        "AutoUpdate": dict(UpdateTrack=""),
        "DSP": dict(Backend="No Audio Output", Volume=0)})
    ini(config / "GFX.ini", {"Settings": dict(InternalResolution=1), "Hardware": dict(VSync=False)})
    (config / "DSUClient.ini").write_text(f"[Server]\nEnabled = True\nEntries = Sunshine:127.0.0.1:{port};\n")
    device = "DSUClient/0/Sunshine"
    (config / "Hotkeys.ini").write_text(
        f"[Hotkeys]\nDevice = {device}\nGeneral/Toggle Pause = Share\nGeneral/Take Screenshot = L3\n"
        "Frame Advance/Frame Advance = R3\nSave State/Save State Slot 1 = `Pad N`\nLoad State/Load State Slot 1 = `Pad S`\n")
    (config / "GCPadNew.ini").write_text(
        f"[GCPad1]\nDevice = {device}\nButtons/A = Circle\nButtons/B = Cross\nButtons/X = Triangle\nButtons/Y = Square\n"
        "Buttons/Z = PS\nButtons/Start = Options\nMain Stick/Up = `Left Y+`\nMain Stick/Down = `Left Y-`\n"
        "Main Stick/Left = `Left X-`\nMain Stick/Right = `Left X+`\nMain Stick/Radius = 100.0\n"
        "Triggers/L = L1\nTriggers/R = R1\nTriggers/L-Analog = L1\nTriggers/R-Analog = R1\n")


class Sunshine:
    def __init__(self, folder, state=None, hidden=True):
        self.folder, self.hidden = Path(folder).resolve() / "profile", hidden
        self.pad, self.memory, self.process = Pad(), None, None
        try:
            profile(self.folder, self.pad.port)
            command = [str(DOLPHIN), "--batch", "--user", str(self.folder), "--exec", str(ROM)]
            if state:
                command += ["--save_state", str(Path(state).resolve())]
            startup = subprocess.STARTUPINFO()
            startup.dwFlags, startup.wShowWindow = subprocess.STARTF_USESHOWWINDOW, 0
            self.process = subprocess.Popen(command, startupinfo=startup)
            deadline = time.monotonic() + 90
            while self.memory is None or not self.pad.clients:
                self.hide()
                if self.process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Dolphin did not start the game")
                try:
                    self.memory = self.memory or Memory(self.process.pid)
                except OSError:
                    pass
                time.sleep(0.2)
            self.hide()
        except BaseException:
            self.close()
            raise

    def hide(self):
        if self.hidden:
            import win32gui
            import win32process
            win32gui.EnumWindows(lambda window, _: win32process.GetWindowThreadProcessId(window)[1] != self.process.pid
                                 or win32gui.ShowWindow(window, 0), None)

    def pulse(self, command, seconds=0.06):
        held, stick = self.pad.held, self.pad.stick
        self.pad.set(held | {command}, stick)
        time.sleep(seconds)
        self.pad.set(held, stick)
        time.sleep(0.04)

    def shot(self):
        """A picture of the game, as the path of its file."""
        shots = self.folder / "ScreenShots"
        before = set(shots.rglob("*.png")) if shots.exists() else set()
        self.pulse("shot")
        for _ in range(60):
            new = set(shots.rglob("*.png")) - before if shots.exists() else set()
            if new:
                time.sleep(0.2)
                return new.pop()
            time.sleep(0.05)
        return None

    def save(self, path):
        """Keep the state of the game in a file."""
        slot = self.folder / "StateSaves/GMSP01.s01"
        old = slot.stat().st_mtime_ns if slot.exists() else 0
        self.pulse("save", 0.1)
        size = -1
        for _ in range(200):
            time.sleep(0.1)
            if slot.exists() and slot.stat().st_mtime_ns != old:
                if slot.stat().st_size == size and size > 0:
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(slot, path)
                    return
                size = slot.stat().st_size
        raise RuntimeError("no state was saved")

    def close(self):
        if self.memory:
            self.memory.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=20)
        self.pad.close()


def buttons(text):
    """`up+a` or `0.5,-0.3+b` as held buttons and a stick."""
    held, stick = set(), [0., 0.]
    for part in filter(None, text.split("+")):
        if part in STICK:
            stick = [a + b for a, b in zip(stick, STICK[part])]
        elif "," in part:
            stick = [float(v) for v in part.split(",")]
        elif part != "wait":
            held.add(part)
    return held, stick


def play(args):
    game = Sunshine(args.folder, args.state and Path(args.folder) / "states" / (args.state + ".state"), not args.show)
    try:
        for step in filter(None, (s.strip() for s in args.script.split(";"))):
            name, *seconds = step.split()
            if name == "shot":
                print("shot", game.shot(), flush=True)
                continue
            game.pad.set(*buttons(name))
            time.sleep(float(seconds[0]) if seconds else 0.1)
            game.pad.set()
            time.sleep(0.05)
        if args.save:
            game.save(Path(args.folder) / "states" / (args.save + ".state"))
            print("saved", args.save)
    finally:
        game.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["play"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("script")
    parser.add_argument("--state")
    parser.add_argument("--save")
    parser.add_argument("--show", action="store_true", help="leave the window visible")
    args = parser.parse_args()
    play(args)


if __name__ == "__main__":
    main()
