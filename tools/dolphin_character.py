"""Play Super Mario Galaxy as Luigi in a temporary Dolphin that this project has opened.

Both games keep one table of constants per character, and the actor's MarioConst holds the
tables and the number of the one in use (Petari, include/Game/Player/MarioConst.hpp). For Luigi the
game calls `mConst->changeTable(1)` when a course starts (MarioActor::init2). `Character.use` makes
the same change: it writes that one number and nothing else, so he moves as Luigi and still
looks like Mario.

Unlike the smg-rl bridge, which opens the game read-only, this module asks Windows for permission
to write. It does so only for the process that the given emulator object started, checks every
address first, and lets go of the permission at once. Loading a state brings Mario back, so
call it again after `load_slot`. No savestate, profile or disc image is changed.
"""
import ctypes as ct
from ctypes import wintypes as wt
import struct

from check_galaxy_constants import JUMPS

NUMBERS = {"mario": 0, "luigi": 1}
ACTOR_BYTES = 0x1200
MAIN, MAIN_BYTES = 0x80000000, 0x1800000


def pointers(raw):
    for offset in range(0, len(raw) - 3, 4):
        value = struct.unpack_from(">I", raw, offset)[0]
        if MAIN <= value <= MAIN + MAIN_BYTES - 16 and value % 4 == 0:
            yield offset, value


def find_const(read, actor):
    """Address of the number in use in the actor's MarioConst, which follows the pointers to the
    tables: Mario's and Luigi's, and in Galaxy 2 a third one that starts like Mario's."""
    heads = [struct.pack(">9f", *JUMPS[who]) for who in ("mario", "luigi", "mario")]
    found = set()
    for _, address in pointers(read(actor, ACTOR_BYTES)):
        words, tables = struct.unpack(">4I", read(address, 16)), 0
        for word, head in zip(words, heads):
            if not MAIN <= word <= MAIN + MAIN_BYTES - 36 or word % 4 or read(word, 36) != head:
                break
            tables += 1
        if tables >= 2 and words[tables] <= 1:
            found.add(address + 4 * tables)
    if len(found) != 1:
        raise RuntimeError(f"expected one MarioConst in the actor, found {len(found)}")
    return found.pop()


def write_word(process, host, value):
    """Four bytes, big-endian, in the memory of a process of ours that is still running."""
    if process.poll() is not None:
        raise RuntimeError("the emulator has closed")
    api = ct.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes, api.OpenProcess.restype = [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE
    api.WriteProcessMemory.argtypes = [wt.HANDLE, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    api.CloseHandle.argtypes = [wt.HANDLE]
    handle = api.OpenProcess(0x0020 | 0x0008, False, process.pid)  # PROCESS_VM_WRITE | PROCESS_VM_OPERATION
    if not handle:
        raise OSError(ct.get_last_error(), "cannot open the emulator for writing")
    try:
        data, done = struct.pack(">I", value), ct.c_size_t()
        if not api.WriteProcessMemory(handle, host, data, 4, ct.byref(done)) or done.value != 4:
            raise OSError(ct.get_last_error(), "cannot write to the emulator")
    finally:
        api.CloseHandle(handle)


class Character:
    def __init__(self, emulator, write=write_word):
        self.emulator, self.write = emulator, write

    def use(self, who, actor):
        """Makes `who` the character of `actor`. Returns the address of the number."""
        reader = self.emulator.memory.reader
        address = find_const(reader.read_bytes, actor)
        self.write(self.emulator.process, reader.mem1 + address - MAIN, NUMBERS[who])
        if self.current(address) != who:
            raise RuntimeError("the game did not keep the character")
        return address

    def current(self, address):
        number = struct.unpack(">I", self.emulator.memory.reader.read_bytes(address, 4))[0]
        return {n: who for who, n in NUMBERS.items()}.get(number)
