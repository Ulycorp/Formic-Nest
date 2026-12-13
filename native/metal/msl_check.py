"""msl_check.py -- compile the translated Metal modules (as the backend assembles them) and print the compiler errors.

Development aid of phase B (Mac). Uses Metal.framework through the Objective-C runtime (ctypes), no Xcode needed.
  python native/metal/msl_check.py [f1|ink|q4|df|all] [--max N] [--out DIR]
"""
import ctypes, ctypes.util, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
metal = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
objc.objc_getClass.restype = ctypes.c_void_p
objc.sel_registerName.restype = ctypes.c_void_p
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p


def msg(obj, name, *args, restype=ctypes.c_void_p, argtypes=None):
    f = ctypes.cast(objc.objc_msgSend, ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *(argtypes or [ctypes.c_void_p] * len(args))))
    return f(obj, objc.sel_registerName(name.encode()), *args)


def nsstr(s):
    return msg(objc.objc_getClass(b"NSString"), "stringWithUTF8String:", s.encode(), argtypes=[ctypes.c_char_p])


def pystr(o):
    p = msg(o, "UTF8String", restype=ctypes.c_char_p) if o else None
    return p.decode() if p else None


def compile_src(src):
    dev = metal.MTLCreateSystemDefaultDevice()
    opts = msg(msg(objc.objc_getClass(b"MTLCompileOptions"), "alloc"), "init")
    msg(opts, "setMathMode:", 1, restype=None, argtypes=[ctypes.c_long])                    # MTLMathModeSafe
    msg(opts, "setMathFloatingPointFunctions:", 1, restype=None, argtypes=[ctypes.c_long])  # Precise
    err = ctypes.c_void_p(0)
    lib = msg(dev, "newLibraryWithSource:options:error:", nsstr(src), opts, ctypes.byref(err),
              argtypes=[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    log = pystr(msg(err.value, "localizedDescription")) if err.value else ""
    return lib, log


def math_src():
    """the stringified math macros, as FM_STR(FM_MATH_FUNCS(__device__ __forceinline__, __int_as_float(0x7f800000)))"""
    s = ""
    for h in ("fm_math.h", "ink_math.h", "vis_math.h"):
        s += open(os.path.join(NATIVE, h)).read().replace("#pragma once", "") + "\n"
    return s


def module(kind, msl):
    pre = open(os.path.join(HERE, "prelude.metal")).read()
    m = math_src()
    if kind == "f1":
        parts = ["typedef unsigned int u32;\n", "FM_MATH_FUNCS(__device__ __forceinline__, __int_as_float(0x7f800000))\n",
                 msl["FV2_KERNEL_SRC"], msl["GRAPH_KERNEL_SRC"], msl["GRAPH_KERNEL_SRC2"], msl["LP_KERNEL_SRC"], msl["KV_PAGED_SRC"]]
    elif kind == "q4":                                    # Formic V2: the module of q4_gpu_compile (native/q4_gpu.inc)
        parts = ["typedef unsigned int u32;\n", "FM_MATH_FUNCS(__device__ __forceinline__, __int_as_float(0x7f800000))\n",
                 msl["FV2_KERNEL_SRC"], msl["Q4_KERNEL_SRC"]]
    elif kind == "df":                                    # the DFlash2 drafter of Formic V2: its own module (fm_q4_df_load)
        return pre + "\n" + msl["Q4DF_KERNEL_SRC"]
    else:
        parts = ["typedef unsigned int u32;\n", "FM_MATH_FUNCS(__device__ __forceinline__, __int_as_float(0x7f800000))\n",
                 "INK_MATH_FUNCS(__device__ __forceinline__)\nVIS_MATH_FUNCS(__device__ __forceinline__)\n",
                 msl["FV2_KERNEL_SRC"], msl["INK_KERNEL_SRC"], msl["INK_FAST_SRC"], msl["INK_GROUP_SRC"], msl["INK_DSPARK_SRC"],
                 msl["LP_KERNEL_SRC"], msl["INK_VISION_SRC"]]
    return pre + "\n#define F3_WARPS 16\n#define F3_KGLOBAL 0\n" + m + "\n".join(parts)


def main():
    import cu2msl
    kinds = [a for a in sys.argv[1:] if a in ("f1", "ink", "q4", "df")] or ["f1", "ink", "q4", "df"]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 25
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    res, ctx = cu2msl.translate_all(cu2msl.apply_patches(cu2msl.read_fragments()))
    msl = {name: m for name, fn, body, m in res}
    ok = True
    for k in kinds:
        src = module(k, msl)
        if out:
            os.makedirs(out, exist_ok=True); open(os.path.join(out, f"module_{k}.metal"), "w").write(src)
        lib, log = compile_src(src)
        errs = [l for l in log.split("\n") if ": error:" in l]
        print(f"== {k}: {'OK' if lib else 'FAIL'} ({len(errs)} errors)")
        if not lib:
            ok = False
            lines = log.split("\n")
            shown = 0
            for i, l in enumerate(lines):
                if ": error:" in l:
                    print("\n".join(lines[i:i + 3])); shown += 1
                    if shown >= mx:
                        break
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
