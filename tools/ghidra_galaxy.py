"""Decompile Galaxy functions by name with Ghidra, from a memory image and a symbol map.

The image comes from tools/dump_game_memory.py; the symbol maps are those of the
decompilation projects (Petari config/RMGE01/symbols.txt for Galaxy 1, Garigari
config/SB4E01/symbols.txt for Galaxy 2). The first run imports the image into a
Ghidra project at 0x80000000 as 32-bit big-endian PowerPC and creates the named
functions; later runs reuse the project. Decompiled C goes to stdout and, with
--out, to one file per function. Images, projects and output stay under
local_assets/ because they hold the game's code.

Stock Ghidra has no Gekko/Broadway language. The paired-single instructions of that
CPU (primary opcodes 4, 56, 57, 60 and 61) are therefore replaced by nops inside the
named functions of the imported copy, and every decompiled function lists the
addresses it lost. Prologues and epilogues use them to save registers, which costs
nothing; vector arithmetic built from them is missing from the output.

With --all, every function of the map is created, and the saved project can be served
to an MCP client by GhidraMCP in headless mode (see docs/REVERSE_ENGINEERING.md).

Run with the PyGhidra environment (GHIDRA_INSTALL_DIR set to a Ghidra 12 folder):
    python tools/ghidra_galaxy.py local_assets/re/smg2_mem1.bin SYMBOLS updateWalkSpeed__5MarioFv
"""
import argparse
from pathlib import Path
import re

BASE = 0x80000000
LANGUAGE = "PowerPC:BE:32:default"
PAIRED_SINGLE = {4, 56, 57, 60, 61}
NOP = b"\x60\x00\x00\x00"
SYMBOL = re.compile(r"(\S+) = \.text:0x([0-9A-Fa-f]+); // type:function size:0x([0-9A-Fa-f]+)")


def symbols(path):
    out = {}
    for line in Path(path).read_text(encoding="utf8", errors="replace").splitlines():
        m = SYMBOL.match(line)
        if m:
            out[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
    return out


def patched(image, table, folder):
    """A copy of the image without paired-single instructions in the named functions."""
    data = bytearray(image.read_bytes())
    for start, size in table.values():
        for at in range(start - BASE, start - BASE + size, 4):
            if 0 <= at < len(data) - 3 and data[at] >> 2 in PAIRED_SINGLE:
                data[at:at + 4] = NOP
    copy = folder / (image.stem + "_ghidra.bin")
    copy.write_bytes(bytes(data))
    return copy


def replaced(original, start, size):
    """Addresses in one function whose paired-single instruction was replaced."""
    return [hex(start + at) for at in range(0, size, 4)
            if original[start - BASE + at] >> 2 in PAIRED_SINGLE]


def open_program(image, project):
    import pyghidra
    pyghidra.start()
    from ghidra.base.project import GhidraProject
    from java.io import File

    project.mkdir(parents=True, exist_ok=True)
    name = image.stem
    if (project / f"{name}.gpr").exists():
        ghidra_project = GhidraProject.openProject(str(project), name)
        return ghidra_project, ghidra_project.openProgram("/", image.name, False)
    ghidra_project = GhidraProject.createProject(str(project), name, False)
    from ghidra.program.model.lang import LanguageID
    from ghidra.program.util import DefaultLanguageService
    language = DefaultLanguageService.getLanguageService().getLanguage(LanguageID(LANGUAGE))
    program = ghidra_project.importProgram(File(str(image)), language, language.getDefaultCompilerSpec())
    tx = program.startTransaction("rebase")
    program.setImageBase(program.getAddressFactory().getDefaultAddressSpace().getAddress(BASE), True)
    program.endTransaction(tx, True)
    ghidra_project.saveAs(program, "/", image.name, True)
    return ghidra_project, program


def ensure_functions(program, table, names):
    from ghidra.program.model.symbol import SourceType
    from ghidra.util.task import TaskMonitor
    from ghidra.app.cmd.disassemble import DisassembleCommand
    from ghidra.program.model.address import AddressSet
    space = program.getAddressFactory().getDefaultAddressSpace()
    manager = program.getFunctionManager()
    from ghidra.program.database.function import OverlappingFunctionException
    from java.lang import IllegalArgumentException
    skipped = []
    tx = program.startTransaction("functions")
    try:
        for name in names:
            start, size = table[name]
            entry = space.getAddress(start)
            if manager.getFunctionAt(entry) is None:
                body = AddressSet(entry, space.getAddress(start + size - 1))
                DisassembleCommand(body, body, True).applyTo(program, TaskMonitor.DUMMY)
                try:
                    manager.createFunction(name, entry, body, SourceType.IMPORTED)
                except (OverlappingFunctionException, IllegalArgumentException):
                    skipped.append(name)  # the map overlaps itself or data in a few places
        for name, (start, size) in table.items():
            if program.getSymbolTable().getPrimarySymbol(space.getAddress(start)) is None:
                program.getSymbolTable().createLabel(space.getAddress(start), name, SourceType.IMPORTED)
    finally:
        program.endTransaction(tx, True)
    return skipped


def decompile(program, table, names):
    from ghidra.app.decompiler import DecompInterface
    from ghidra.util.task import TaskMonitor
    space = program.getAddressFactory().getDefaultAddressSpace()
    iface = DecompInterface()
    iface.openProgram(program)
    out = {}
    for name in names:
        function = program.getFunctionManager().getFunctionAt(space.getAddress(table[name][0]))
        result = iface.decompileFunction(function, 120, TaskMonitor.DUMMY)
        out[name] = (result.getDecompiledFunction().getC() if result.decompileCompleted()
                     else f"/* decompilation failed: {result.getErrorMessage()} */")
    iface.dispose()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path)
    p.add_argument("symbols", type=Path)
    p.add_argument("functions", nargs="*", help="Mangled names from the symbol map")
    p.add_argument("--all", action="store_true",
                   help="Create every function of the symbol map (for browsing the project with GhidraMCP)")
    p.add_argument("--project", type=Path, help="Ghidra project folder (default: next to the image)")
    p.add_argument("--out", type=Path, help="Folder for one .c file per function")
    args = p.parse_args()
    table = symbols(args.symbols)
    missing = [n for n in args.functions if n not in table]
    if missing:
        raise SystemExit(f"Not in the symbol map: {missing}")
    image = args.image.resolve()
    folder = (args.project or image.parent / "ghidra").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / (image.stem + "_ghidra.bin")
    if not copy.exists():
        patched(image, table, folder)
    ghidra_project, program = open_program(copy, folder)
    original = image.read_bytes()
    try:
        skipped = ensure_functions(program, table, list(table) if args.all else args.functions)
        if skipped:
            print(f"// {len(skipped)} functions overlap others in the map and were skipped: {skipped[:5]}")
        code = decompile(program, table, args.functions)
        ghidra_project.save(program)
    finally:
        ghidra_project.close()
    for name, text in code.items():
        lost = replaced(original, *table[name])
        if lost:
            text = f"/* paired-single instructions replaced by nops at: {' '.join(lost)} */\n" + text
        print(f"// {name}\n{text}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.c").write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
