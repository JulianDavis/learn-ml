// Ghidra headless post-script: decompile one function of the current program
// and write the C text to <output directory>/<program name>.c
//
// Arguments: <output directory> [function name, default "f"]
//
// Driven by asmlab/listing/ghidra.py. The text is Ghidra's own. Five things
// are set up before decompiling, each because our build differs from a
// function inside a real firmware image in a way that would otherwise hide
// what the function computes:
//
// 1. The function is renamed "func", so the text does not carry its source name.
// 2. Our builds put the function at the ELF entry point, which makes Ghidra
//    treat it as a program entry with no arguments and no result. It is given
//    the ordinary calling convention instead.
// 3. The decompiler is told to respect read-only memory, so constants loaded
//    from the literal pool appear as their values, not as references to
//    unnamed data.
// 4. With no callers to look at, the decompiler sometimes decides a function
//    returns nothing and drops the value left in r0. When that happens, the
//    parameters it worked out are kept, the return type is set to a 32-bit
//    unsigned integer, and the function is decompiled again. A file
//    <program name>.forced is written to record it.
// 5. Every computed jump inside the function is marked as a return. GCC in
//    ARM mode sometimes reuses lr as a scratch register after saving it, and
//    Ghidra then reads the closing "pop {pc}" as a jump through an unknown
//    table and prints a call to UNRECOVERED_JUMPTABLE in place of the return.
//    The functions we build contain no jump tables (the dataset builder
//    rejects any build with a data section), so a computed jump can only be
//    a return. This is the override an analyst would set by hand.

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.data.UnsignedIntegerDataType;
import ghidra.program.model.data.VoidDataType;
import ghidra.program.model.listing.FlowOverride;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.HighFunctionDBUtil;
import ghidra.program.model.symbol.FlowType;
import ghidra.program.model.symbol.SourceType;

public class AsmlabDecompile extends GhidraScript {
    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        String outDir = args[0];
        String name = args.length > 1 ? args[1] : "f";
        String program = currentProgram.getName();

        Function target = null;
        for (Function fn : currentProgram.getFunctionManager().getFunctions(true)) {
            if (fn.getName().equals(name)) {
                target = fn;
                break;
            }
        }
        String text = "";
        if (target != null) {
            target.setName("func", SourceType.USER_DEFINED);
            target.setCallingConvention("__stdcall");
            for (MemoryBlock block : currentProgram.getMemory().getBlocks()) {
                if (block.isExecute()) {
                    block.setWrite(false);
                }
            }

            int overridden = 0;
            for (Instruction instruction : currentProgram.getListing().getInstructions(target.getBody(), true)) {
                FlowType flow = instruction.getFlowType();
                if (flow.isJump() && flow.isComputed()) {
                    instruction.setFlowOverride(FlowOverride.RETURN);
                    overridden++;
                }
            }
            println("asmlab: " + program + ": " + overridden + " computed jump(s) marked as returns");

            DecompInterface decompiler = new DecompInterface();
            DecompileOptions options = new DecompileOptions();
            options.grabFromProgram(currentProgram);
            decompiler.setOptions(options);
            decompiler.openProgram(currentProgram);

            DecompileResults result = decompiler.decompileFunction(target, 60, monitor);
            if (result.decompileCompleted()) {
                HighFunction high = result.getHighFunction();
                if (high.getFunctionPrototype().getReturnType() instanceof VoidDataType) {
                    HighFunctionDBUtil.commitParamsToDatabase(high, true,
                            HighFunctionDBUtil.ReturnCommitOption.NO_COMMIT, SourceType.ANALYSIS);
                    target.setReturnType(UnsignedIntegerDataType.dataType, SourceType.ANALYSIS);
                    result = decompiler.decompileFunction(target, 60, monitor);
                    Files.write(Paths.get(outDir, program + ".forced"), new byte[0]);
                }
            }
            if (result.decompileCompleted()) {
                text = result.getDecompiledFunction().getC();
            }
            decompiler.dispose();
        }
        // An empty file records a failure; the driver reports it.
        Files.write(Paths.get(outDir, program + ".c"), text.getBytes(StandardCharsets.UTF_8));
    }
}
