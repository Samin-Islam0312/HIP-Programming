/*
amd_explore.cpp — a READ-ONLY exploration pass for AMD (amdgcn) device modules.

Purpose: walk a HIP device module and print, for each function, whether it is a
kernel and every floating-point operation it contains, with source location.
It instruments NOTHING and modifies NOTHING — it is purely for learning what
gfx942 (MI300A) IR looks like before trusting the full PaFEx pass on it.

This is deliberately standalone and minimal. It is NOT the PaFEx device pass;
it shares none of its code. Think of it as a microscope, not a tool.

BUILD (against ROCm's LLVM on odyssey):
  /opt/rocm-7.2.4/lib/llvm/bin/clang++ -fPIC -shared \
      -I/opt/rocm-7.2.4/lib/llvm/include \
      amd_explore.cpp -o AmdExplore.so

RUN (on a HIP device .bc or .ll):
  # first get device IR from a HIP source:
  /opt/rocm-7.2.4/lib/llvm/bin/clang++ -O0 -g --offload-arch=gfx942 \
      --cuda-device-only -emit-llvm -c test.hip -o test_device.bc
  # then explore it:
  /opt/rocm-7.2.4/lib/llvm/bin/opt -load-pass-plugin=./AmdExplore.so \
      -passes="amd-explore" test_device.bc -o /dev/null

  (-o /dev/null because we never change the module; we only print.)
*/
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/Passes/PassBuilder.h"
#if __has_include("llvm/Passes/PassPlugin.h")
#include "llvm/Passes/PassPlugin.h"
#elif __has_include("llvm/Plugins/PassPlugin.h")
#include "llvm/Plugins/PassPlugin.h"
#endif
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

namespace {

// Describe one FP-relevant instruction in human terms.
// Returns empty string if the instruction is not floating-point-relevant.
//
// Fix (over-reporting): the previous version flagged EVERY llvm.amdgcn.*
// intrinsic as FP. Most amdgcn intrinsics are integer/wave/control ops
// (workitem.id, mbcnt, ballot, readfirstlane, s.sleep, s.sendmsg, ...). Only a
// small set are floating-point. We match that set explicitly, so the explorer
// stops counting wave/control intrinsics inside __ockl_* library bodies as FP.
static bool isFpAmdgcnIntrinsic(StringRef N) {
    // genuinely floating-point amdgcn intrinsics relevant to exceptions
    return N.starts_with("llvm.amdgcn.rcp")     ||  // reciprocal 1/x
           N.starts_with("llvm.amdgcn.sqrt")    ||  // sqrt
           N.starts_with("llvm.amdgcn.rsq")     ||  // reciprocal sqrt
           N.starts_with("llvm.amdgcn.fma")     ||  // fma variants
           N.starts_with("llvm.amdgcn.fmul")    ||
           N.starts_with("llvm.amdgcn.fdiv")    ||
           N.starts_with("llvm.amdgcn.div.")    ||  // div.scale, div.fixup, div.fmas
           N.starts_with("llvm.amdgcn.fract")   ||
           N.starts_with("llvm.amdgcn.ldexp")   ||
           N.starts_with("llvm.amdgcn.frexp")   ||
           N.starts_with("llvm.amdgcn.fmed3")   ||  // float median (min/max-ish)
           N.starts_with("llvm.amdgcn.cvt.");       // FP format conversions
}

static std::string describeFP(const Instruction &I) {
    Type *Ty = I.getType();
    bool isF = Ty->isFloatTy() || Ty->isDoubleTy() || Ty->isHalfTy();

    switch (I.getOpcode()) {
        case Instruction::FAdd: return isF ? "fadd" : "";
        case Instruction::FSub: return isF ? "fsub" : "";
        case Instruction::FMul: return isF ? "fmul" : "";
        case Instruction::FDiv: return isF ? "fdiv" : "";
        case Instruction::FRem: return isF ? "frem" : "";
        case Instruction::Call: {
            const auto *CI = dyn_cast<CallInst>(&I);
            if (!CI) return "";
            const Function *Callee = CI->getCalledFunction();
            if (!Callee || !Callee->hasName()) return "";
            StringRef N = Callee->getName();
            // Generic FP intrinsics
            if (N.starts_with("llvm.sqrt"))    return ("call " + N).str();
            if (N.starts_with("llvm.fma."))    return ("call " + N).str();
            if (N.starts_with("llvm.fmuladd")) return ("call " + N).str();
            // AMD-specific intrinsics — ONLY the floating-point ones
            if (N.starts_with("llvm.amdgcn.")) {
                if (isFpAmdgcnIntrinsic(N))
                    return ("AMDGCN FP intrinsic " + N).str();
                return "";   // integer/wave/control amdgcn op: not FP, skip
            }
            // OCML math library (ROCm's libdevice analogue)
            if (N.starts_with("__ocml_"))      return ("OCML call " + N).str();
            return "";
        }
        default:
            return "";
    }
}

// Print the source location of an instruction. Fix (inlined-at chain): math
// functions like sqrt/logb/fma are inline wrappers in __clang_hip_math.h, so
// the LEAF DebugLoc points into that header, not the user kernel. The DebugLoc
// carries an "inlined-at" chain recording the call stack of inlines; walking it
// to the outermost frame recovers the kernel-level call site. We print the leaf
// (where the op textually lives) AND, when different, the outermost origin
// (the kernel line the user actually wrote).
static void printLoc(const Instruction &I) {
    const DebugLoc &DL = I.getDebugLoc();
    if (!DL) { errs() << " @ <no debug loc>"; return; }

    DILocation *Leaf = DL.get();
    if (!Leaf) { errs() << " @ line " << DL.getLine(); return; }

    // leaf: where the instruction physically is (possibly inside a header)
    errs() << " @ " << Leaf->getFilename() << ":" << Leaf->getLine();

    // walk inlined-at to the outermost frame
    DILocation *Outer = Leaf;
    while (DILocation *Next = Outer->getInlinedAt())
        Outer = Next;

    // if the op was inlined from elsewhere, show the originating kernel site
    if (Outer != Leaf)
        errs() << "  (inlined into " << Outer->getFilename()
               << ":" << Outer->getLine() << ")";
}

class AmdExplore : public PassInfoMixin<AmdExplore> {
public:
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
        Triple T(M.getTargetTriple());

        errs() << "=====================================================\n";
        errs() << "[amd-explore] module: " << M.getName() << "\n";
        errs() << "[amd-explore] triple: " << T.str() << "\n";
        errs() << "[amd-explore] arch:   ";
        if (T.getArch() == Triple::amdgcn)        errs() << "amdgcn (AMD) <-- this is what we want\n";
        else if (T.getArch() == Triple::nvptx64)  errs() << "nvptx64 (NVIDIA)\n";
        else                                       errs() << "other / host\n";
        errs() << "=====================================================\n";

        unsigned totalKernels = 0, totalFP = 0;

        for (Function &F : M) {
            if (F.isDeclaration()) continue;

            bool isKernel = (F.getCallingConv() == CallingConv::AMDGPU_KERNEL);

            // Count FP ops in this function first, so we can skip noise.
            std::vector<std::pair<const Instruction*, std::string>> fps;
            for (BasicBlock &BB : F)
                for (Instruction &I : BB) {
                    std::string d = describeFP(I);
                    if (!d.empty()) fps.push_back({&I, d});
                }

            // Only print functions that are kernels OR contain FP ops.
            if (!isKernel && fps.empty()) continue;

            std::string raw = F.getName().str();
            std::string pretty = demangle(raw);

            errs() << "\n" << (isKernel ? "[KERNEL] " : "[device fn] ");
            errs() << pretty;
            if (pretty != raw) errs() << "   (mangled: " << raw << ")";
            errs() << "\n";
            errs() << "   calling conv: " << F.getCallingConv()
                   << (isKernel ? " (AMDGPU_KERNEL)" : "") << "\n";
            errs() << "   FP operations: " << fps.size() << "\n";

            if (isKernel) totalKernels++;
            totalFP += fps.size();

            for (auto &p : fps) {
                errs() << "      " << p.second;
                printLoc(*p.first);
                errs() << "\n";
            }
        }

        errs() << "\n=====================================================\n";
        errs() << "[amd-explore] SUMMARY: " << totalKernels
               << " kernel(s), " << totalFP << " FP operation(s) total\n";
        errs() << "=====================================================\n";

        return PreservedAnalyses::all();   // we changed nothing
    }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo
llvmGetPassPluginInfo() {
    return {
        LLVM_PLUGIN_API_VERSION, "AmdExplore", "v0.1",
        [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                    if (Name == "amd-explore") {
                        MPM.addPass(AmdExplore());
                        return true;
                    }
                    return false;
                });
        }
    };
}
