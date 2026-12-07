"""Module 0 environment checks. Supplied; nothing here for the learner to write.

Compiles sample.c for every instruction set and compiler, disassembles it,
runs it in the emulator, and compares against a native run. Then checks that
PyTorch can train on the GPU.
"""

import ctypes
import random
from pathlib import Path

import pytest

from asmlab import paths
from asmlab.build.toolchain import BuildConfig, build, build_native
from asmlab.exec.emu import Emulator, Image, to_signed32
from asmlab.listing.disasm import disassemble, format_listing

SAMPLE = Path(__file__).resolve().parent.parent / "sample.c"
CONFIGS = [
    BuildConfig(isa, compiler, opt)
    for isa in ("thumb", "arm")
    for compiler in ("gcc", "clang")
    for opt in ("O0", "O2")
]


@pytest.fixture(scope="module")
def native():
    lib = ctypes.CDLL(str(build_native(SAMPLE, paths.build_dir("m00"))))
    lib.mix.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.mix.restype = ctypes.c_uint32
    lib.clamp_add.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.clamp_add.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module", params=CONFIGS, ids=lambda c: c.name)
def built(request):
    cfg = request.param
    image = Image(build(SAMPLE, cfg, paths.build_dir("m00")))
    return cfg, image


def test_disassembles(built):
    cfg, image = built
    for name in ("mix", "clamp_add"):
        assert image.functions[name].thumb == (cfg.isa == "thumb")
        insns = disassemble(image, name, cfg.mclass)
        # Clang at O2 reduces clamp_add to "qadd; bx lr", so two is the floor.
        assert len(insns) >= 2, format_listing(insns)
        assert sum(len(i.raw) for i in insns) == image.functions[name].size


def test_literal_pools_are_data_not_instructions(built):
    # mix() uses two 32-bit constants. Where the compiler puts them in a
    # literal pool, they must come out as .word lines.
    cfg, image = built
    insns = disassemble(image, "mix", cfg.mclass)
    words = {i.operands for i in insns if i.mnemonic == ".word"}
    pool_loads = [i for i in insns if i.mnemonic.startswith("ldr") and "pc" in i.operands]
    if pool_loads:
        assert words & {"0x811c9dc5", "0x01000193"}, format_listing(insns)


def test_mix_matches_native(built, native):
    cfg, image = built
    emu = Emulator(image, cfg.mclass)
    rng = random.Random(0)
    for _ in range(50):
        x, rounds = rng.getrandbits(32), rng.randrange(0, 40)
        assert emu.call("mix", x, rounds) == native.mix(x, rounds), (x, rounds)


def test_clamp_add_matches_native(built, native):
    cfg, image = built
    emu = Emulator(image, cfg.mclass)
    rng = random.Random(1)
    edge = [0, 1, -1, 2**31 - 1, -(2**31)]
    cases = [(a, b) for a in edge for b in edge]
    cases += [(rng.randrange(-(2**31), 2**31), rng.randrange(-(2**31), 2**31)) for _ in range(50)]
    for a, b in cases:
        assert to_signed32(emu.call("clamp_add", a, b)) == native.clamp_add(a, b), (a, b)


def test_runaway_function_is_stopped(built):
    cfg, image = built
    from asmlab.exec.emu import EmuTimeout

    with pytest.raises(EmuTimeout):
        Emulator(image, cfg.mclass).call("mix", 1, 0xFFFFFFFF, max_insns=10_000)


def test_gpu_forward_and_backward():
    import torch

    assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
    device = torch.device("cuda")
    model = torch.nn.Linear(64, 8).to(device)
    x = torch.randn(32, 64, device=device)
    loss = model(x).pow(2).mean()
    loss.backward()
    assert model.weight.grad is not None
    assert model.weight.grad.device.type == "cuda"
    assert torch.isfinite(loss).item()
