// LLVM's public C ABI, narrow declarations used by this Linux prototype.
// Opaque refs are pointers. LLVMTypeKind: LLVMFloatTypeKind=2, LLVMVectorTypeKind=13.
#pragma once
#include <cstddef>
using Ref = void*;
extern "C" {
Ref LLVMGetInsertBlock(Ref);
Ref LLVMGetBasicBlockParent(Ref);
Ref LLVMTypeOf(Ref);
int LLVMGetTypeKind(Ref);
Ref LLVMGetElementType(Ref);
Ref LLVMIsAConstantFP(Ref);
Ref LLVMIsAConstant(Ref);
Ref LLVMGetAggregateElement(Ref, unsigned);
double LLVMConstRealGetDouble(Ref, int*);
const char* LLVMGetValueName2(Ref, size_t*);
unsigned LLVMGetVectorSize(Ref);
Ref LLVMGetGlobalParent(Ref);
Ref LLVMGetModuleContext(Ref);
Ref LLVMInt32TypeInContext(Ref);
Ref LLVMFunctionType(Ref, Ref*, unsigned, int);
Ref LLVMGetNamedFunction(Ref, const char*);
Ref LLVMAddFunction(Ref, const char*, Ref);
Ref LLVMConstInt(Ref, unsigned long long, int);
Ref LLVMGetUndef(Ref);
Ref LLVMBuildExtractElement(Ref, Ref, Ref, const char*);
Ref LLVMBuildInsertElement(Ref, Ref, Ref, Ref, const char*);
Ref LLVMBuildCall2(Ref, Ref, Ref, Ref*, unsigned, const char*);
Ref LLVMConstReal(Ref, double);
Ref LLVMConstVector(Ref*, unsigned);
void LLVMAddSymbol(const char*, void*);
}
