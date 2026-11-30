/*
Copyright (c) 2015 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include "clang/Basic/SourceLocation.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Tooling/Tooling.h"
#include "clang/Tooling/Core/Replacement.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "DavC310TargetRecipe.h"
#include "CudaVec3AbiBoundary.h"
#include "ReplacementsFrontendActionFactory.h"
#include "PackedRecordBoundary.h"
#include "Statistics.h"
#include "Scalar64Lowering.h"
#include "NttpVoidCall.h"
#include "HostPointerSwap.h"
#include "SharedWordAlignment.h"
#include "KernelThreadBounds.h"
#include "DynamicWarpGroups.h"
#include "LocalHeader.h"
#include "DeviceAggregateInlining.h"

namespace ct = clang::tooling;
namespace mat = clang::ast_matchers;
using namespace llvm;
namespace clang { class MacroInfo; }

/**
  * A FrontendAction that ascifies CUDA programs.
  */
class AscifyAction : public clang::ASTFrontendAction,
                     public mat::MatchFinder::MatchCallback {
private:
  struct SemanticRewriteRange {
    clang::FileID file;
    unsigned beginOffset;
    unsigned endOffset;
  };

  struct NvidiaSampleHelperInclude {
    clang::SourceLocation hashLocation;
    clang::SourceLocation filenameEnd;
  };

  enum class NvidiaSampleHelperMacroKind {
    CheckCudaErrors,
    GetLastCudaError,
  };

  struct NvidiaSampleHelperMacroCandidate {
    NvidiaSampleHelperMacroKind kind;
    clang::SourceLocation nameLocation;
    SemanticRewriteRange invocationRange;
    bool statusDomainProven = false;
    bool rewritten = false;
  };

  struct NvidiaSampleFindDeviceCandidate {
    clang::SourceLocation nameLocation;
    SemanticRewriteRange rewriteRange;
    bool rewritten = false;
  };

  struct NvidiaSampleSMCoresCandidate {
    clang::SourceLocation nameLocation;
    SemanticRewriteRange rewriteRange;
    std::string target;
  };

  struct NvidiaSampleExpandedMacroCandidate {
    clang::SourceLocation location;
    SemanticRewriteRange range;
    std::string text;
  };

  struct NvidiaSampleTemplateGuard {
    clang::SourceLocation insertionLocation;
    SemanticRewriteRange anchorRange;
    std::string text;
  };

  struct NvidiaSampleInactiveBranch {
    clang::SourceLocation opener;
    clang::SourceLocation insertionLocation;
    SemanticRewriteRange bodyRange;
    bool skipped = false;
    bool needed = false;
  };

  ct::Replacements *replacements = nullptr;
  LocalHeaderRewriteContext *localHeaderContext = nullptr;
  const ascify::HostCxxRootInputWitness *hostRootInput = nullptr;
  // Identity only for main.cpp's unmodified host mapping, including selected
  // standalone headers. Never consult this for SDK or profiler admission.
  const ascify::HostCxxRootInputWitness *unmodifiedHostInput = nullptr;
  bool isWitnessedProfilerHostRoot(clang::FileID file);
  std::string contextualPragmaEvents;
  ascify::PackedRecordBoundary packedRecords;
  ascify::SharedWordAlignmentPlan sharedWordAlignmentPlan;
  ascify::KernelThreadBoundPlan kernelThreadBoundPlan;
  bool trustedKernelBoundQualifier(llvm::StringRef, clang::SourceLocation);
  std::map<unsigned, LocalKernelThreadBoundPolicy> kernelThreadBoundHeaderPolicies;
  bool stageKernelThreadBoundFact(const ascify::PureSimtKernelThreadBound &);
  bool prepareKernelThreadBoundHeaderPolicies();
  bool finalizePackedRecordEdits(const std::vector<ct::Replacement> &owned);
  void recordContextPragmaSource(clang::FileID file);
  std::set<std::string> siblingSourceMacroContextUsers;
  std::set<std::string> systemSourceMacroContextUsers;
  ascify::FrontendCompatibilityConfig frontendCompatibility;
  std::set<unsigned> rewrittenFrontendHostMathOffsets;
  std::set<unsigned> preservedHostMathCalleeOffsets;
  std::set<unsigned> provedSmSelectorOffsets;
  bool frontendHostMathBuiltinMacroDefined = false;
  std::set<unsigned> macroAlteredFrontendHostMathFileIds;
  std::set<unsigned> verifiedFrontendHostMathEntryFileIds;
  bool frontendHostMathGuardModified = false;
  std::set<unsigned> verifiedFrontendCgEntryFileIds;
  struct OriginalCgInput {
    std::string path;
    std::string sha256;
    std::uint64_t device = 0, file = 0, size = 0;
  };
  std::vector<OriginalCgInput> originalCgInputs;
  std::vector<std::string> originalCgIncludes;
  std::string originalCgSdkRoot;
  std::string originalCgControlSite;
  bool originalCgInquiry = false;
  const clang::MacroInfo *originalCgCompilerDefaultMacro = nullptr;
  clang::SourceLocation originalCgCompilerDefaultDefinition;
  OriginalCgInput originalCgCompilerDefaultInput;
  bool proveOriginalCgCompilerDefault(const clang::MacroInfo *macro,
      clang::SourceLocation identifier, bool capture);
  bool proveOriginalCgInclude(clang::SourceLocation location,
      const clang::Token &includeToken, llvm::StringRef name, bool angled,
      clang::CharSourceRange filenameRange, llvm::StringRef searchPath,
      llvm::StringRef resolvedPath,
      std::string &error);
  bool sealOriginalCgProviders();
  std::set<unsigned> macroAlteredFrontendCgFileIds;
  bool frontendCgControlModified = false;
  clang::SourceLocation fullWarpCompilerIncludeFailure;
  std::set<clang::FileID> enteredSourceFileIds;
  std::map<unsigned, std::string> uniformNativeStdioIncludes;
  std::map<std::string, clang::SourceLocation> Ifndefs;
  std::vector<clang::SourceRange> SkippedSourceRanges;
  std::vector<SemanticRewriteRange> SemanticRewriteRanges;
  ascify::Scalar64Plan scalar64Plan;
  ascify::DynamicWarpGroupStats dynamicWarpGroups;
  std::vector<std::pair<std::string,clang::SourceLocation>> dynamicWarpMacroEvents;
  bool sealDynamicWarpGroupInputs();
  std::string capturedDynamicProjectionName;
  ascify::NttpVoidCallPlan nttpVoidCallPlan;
  ascify::HostPointerSwapPlan hostPointerSwapPlan;
  std::vector<SemanticRewriteRange> cudaLaneIdMacroRanges;
  std::set<unsigned> rewrittenCudaLaneIdOffsets;
  std::set<unsigned> rewrittenCudaPackedSadOffsets;
  struct CudaAttributeGuard {
    clang::SourceLocation begin;
    clang::SourceLocation end;
    clang::SourceLocation host;
    clang::SourceLocation device;
    bool functionProven = false;
  };
  std::vector<CudaAttributeGuard> cudaAttributeGuards;
  bool cudaAttributeControlModified = false;
  bool deviceTemplateAttributeMacroConflict = false;
  std::set<unsigned> deviceAggregateRequiredHelperOffsets;
  bool deviceAggregateTokenMacroConflict = false;
  ascify::DeviceNativeMacroEvidence deviceAggregateMacroEvidence;
  std::set<std::string> deviceAggregateResolvedIncludes;
  struct DeviceAggregateInclude {
    clang::SourceLocation hash;clang::CharSourceRange range;
    std::string spelling,resolved,search;bool angled=false,literal=false;
  };
  std::vector<DeviceAggregateInclude> deviceAggregateIncludeEdges;
  std::vector<SemanticRewriteRange> nvidiaSampleHelperMacroRanges;
  std::vector<NvidiaSampleHelperMacroCandidate>
      nvidiaSampleHelperMacroCandidates;
  std::vector<NvidiaSampleFindDeviceCandidate>
      nvidiaSampleFindDeviceCandidates;
  std::vector<NvidiaSampleSMCoresCandidate> nvidiaSampleSMCoresCandidates;
  std::vector<NvidiaSampleSMCoresCandidate> nvidiaSampleCheckCapabilitiesCandidates;
  std::vector<NvidiaSampleExpandedMacroCandidate> nvidiaSampleExpandedMacros;
  std::vector<SemanticRewriteRange> nvidiaSampleMacroObservationRanges;
  struct PreservedMaxFallback {
    clang::SourceLocation guardName;
    clang::SourceLocation definitionName;
    SemanticRewriteRange range;
    std::string parameterLeft, parameterRight;
    std::vector<std::string> replacementTokens;
    bool originallyActive = false;
  };
  std::vector<PreservedMaxFallback> preservedMaxFallbacks;
  std::set<unsigned> preservedMaxTokenLocations;
  std::vector<SemanticRewriteRange> preservedMaxInvocationRanges;
  const clang::MacroInfo *preservedMaxProvider = nullptr;
  bool preservedMaxProviderIsCaller = false;
  bool preservedMaxNeeded = false;
  bool preservedMaxReplayRequired = false;
  struct DirectImageNode {
    clang::FileID file;
    std::string path, sha256;
    std::uint64_t device = 0, inode = 0, size = 0;
  };
  struct DirectImageInclude {
    clang::SourceLocation hash, end;
    std::string path;
    std::uint64_t device = 0, inode = 0;
    bool skipped = false;
  };
  struct DirectImageWitness {
    DirectImageInclude cudaRoot, imageRoot, cudaString, imageString, utilityInclude;
    DirectImageNode cuda, image, string, utility;
    std::vector<DirectImageInclude> repeats;
    std::string rootSha256;
    const clang::MacroInfo *max = nullptr, *epsilon = nullptr;
    const clang::MacroInfo *guards[3] = {nullptr, nullptr, nullptr};
    clang::SourceLocation invocation;
    bool requested = false, invalid = false;
  } directImageWitness;
  struct DirectImageUtilityMacroUse {
    std::string name;
    clang::SourceLocation token, spelling, expansion, definition;
    clang::SourceRange range;
    const clang::MacroInfo *macro = nullptr;
    bool arguments = false, ambiguous = false;
    DirectImageNode provider;
  };
  struct DirectImageUtilityControl {
    std::string name, kind;
    clang::SourceLocation location;
    const clang::MacroInfo *macro = nullptr;
  };
  std::vector<DirectImageUtilityMacroUse> directImageUtilityMacroUses;
  std::vector<DirectImageUtilityControl> directImageUtilityControls;
  bool directImageUtilityInvalid = false;
  void recordDirectImageUtilityControl(llvm::StringRef name, llvm::StringRef kind,
      clang::SourceLocation location, const clang::MacroInfo *macro);
  void observeDirectImageUtilityMacro(const clang::Token &name,
      const clang::MacroDefinition &definition, clang::SourceRange range,
      const clang::MacroArgs *arguments);
  bool sealDirectImageUtility();
  bool isProvedDirectImageUtilityFile(clang::FileID file);
  void observeDirectImageInclude(clang::SourceLocation hash,
      const clang::Token &directive, llvm::StringRef name,
      clang::CharSourceRange range, llvm::StringRef resolved,
      const clang::Module *module);
  void observeDirectImageEntry(clang::FileID file, bool firstPhysicalEntry);
  void observeDirectImageSkip(const clang::FileEntry &entry,
      const clang::Token &filename, llvm::StringRef resolved);
  bool directImageNodeMatches(const DirectImageNode &node, unsigned role);
  bool directImageIncludeContains(const DirectImageInclude &include,
      clang::SourceLocation location);
  bool isProvedDirectImageInstance(clang::SourceLocation location);
  bool requestDirectImageMaxReplay(const clang::Token &name,
      const clang::MacroDefinition &definition, clang::SourceRange range,
      const clang::MacroArgs *arguments);
  bool sealDirectImageWitness();
  std::vector<NvidiaSampleTemplateGuard> nvidiaSampleTemplateGuards;
  std::vector<NvidiaSampleInactiveBranch> nvidiaSampleInactiveBranches;
  std::vector<SemanticRewriteRange> provenKernelAttributeCalleeRanges;
  std::vector<NvidiaSampleHelperInclude> nvidiaSampleHelperIncludes;
  std::set<std::string> recognizedNvidiaSampleHelperPaths;
  std::set<unsigned> nvidiaSampleHelperNormalMacroOffsets;
  std::set<unsigned> nvidiaSampleFindDeviceNormalOffsets;
  std::set<unsigned> nvidiaSampleSMCoresNormalOffsets;
  std::set<unsigned> nvidiaSampleCheckCapabilitiesNormalOffsets;
  bool nvidiaSampleSMCoresUnsupportedUse = false;
  std::vector<bool> nvidiaSampleHelperCudaFileStack;
  std::vector<clang::FileID> nvidiaSampleRetainedFileIds;
  std::set<unsigned> nvidiaSampleRetainedFileIdHashes;
  // FileIDs whose first EnterFile callback already carried a system
  // characteristic.  A later #pragma system_header notification must not be
  // able to promote an ordinary project/preinclude file into this set.
  std::set<unsigned> trustedSystemFileIds;
  std::set<std::pair<std::uint64_t, std::uint64_t>>
      initiallyTrustedSystemFileIdentities;
  std::set<std::pair<std::uint64_t, std::uint64_t>>
      initiallyUntrustedSystemFileIdentities;
  // Physical identities admitted on their first EnterFile callback by an
  // exact frozen NVIDIA helper-functions closure member. This is deliberately
  // independent of later system_header state.
  std::set<std::pair<std::uint64_t, std::uint64_t>>
      frozenNvidiaSampleMacroProviderIdentities;
  std::set<std::pair<std::uint64_t, std::uint64_t>>
      frozenNvidiaSampleDirectFunctionsRootIdentities;
  std::set<unsigned> frozenNvidiaSampleDirectFunctionsRootFileIds;
  bool frozenOfficialNvidiaSampleHelperFunctionsSeen = false;
  bool frozenNvidiaSampleInternalImageMaxExpansionSeen = false;
  unsigned preprocessorConditionalDepth = 0;
  bool nvidiaSampleHelperUnsupportedMacroUse = false;
  bool nvidiaSampleHelperUnsupportedDeclarationUse = false;
  bool nvidiaSampleHelperRewriteFailed = false;
  bool nvidiaSampleHelperOutputMacroEverDefined = false;
  bool nvidiaSampleHelperPendingMacroGeneratedPragma = false;
  std::set<unsigned> nvidiaSampleOpenMPParallelPragmaLines;
  bool ascifyCudaCompatDeclarationConflict = false;
  bool cudaDeviceSymbolGeneratedNameConflict = false;
  bool ascifyCudaCompatIncludeConflict = false;
  bool ascifyCudaCompatActiveMacroConflict = false;
  std::string ascifyCudaCompatActiveMacroConflictName;
  bool nvidiaSampleFrozenProfileMacroConflict = false;
  bool nvidiaSampleHelperReadyToCommit = false;
  bool nvidiaSampleHelperRawAuditCompleted = false;
  unsigned nvidiaSampleCheckCudaErrorsRewrites = 0;
  unsigned nvidiaSampleGetLastCudaErrorRewrites = 0;
  unsigned nvidiaSampleFindCudaDeviceRewrites = 0;
  std::unique_ptr<mat::MatchFinder> Finder;
  ascify::DavC310TargetRecipe davC310TargetRecipe;
  bool firstHeader = false;
  bool needsCudaCompatHeader = false;
  bool needsCudaVec3LayoutHeader = false;
  bool needsCudaTextureHeader = false;
  // Graph-using samples need the pitched-copy descriptor leaf header
  // (texture_types.hpp) for cudaMemcpy3DParms and the make_cuda* helpers.
  bool needsGraphTextureTypesHeader = false;
  std::set<unsigned> cudaTextureLiteralOffsets;
  std::set<unsigned> cudaTextureRequiredHelperOffsets;
  bool isAdmittedCudaTextureMacroUse(clang::SourceLocation location);
  bool cudaRuntimeApiHeaderAdmitted = false;
  bool cudaProfilerApiHeaderAdmitted = false;
  struct ProfilerHasIncludeObservation {
    clang::SourceLocation location;
    std::string resolvedPath;
    const clang::FileEntry *entry = nullptr;
    bool physicalSdk = false;
  };
  struct ProfilerAvailabilityCandidate {
    clang::FileID file;
    clang::SourceLocation ifLocation;
    clang::SourceLocation includeLocation;
    clang::SourceLocation endifLocation;
    unsigned operandBegin = 0;
    unsigned operandEnd = 0;
    unsigned includeBegin = 0;
    unsigned endifBegin = 0;
    unsigned resumeOffset = 0;
    unsigned flagBegin = 0;
    std::string flag;
    std::string sdkPath;
    const clang::FileEntry *lookupEntry = nullptr;
    std::set<unsigned> builtinOffsets;
    bool lookupProved = false;
    bool includeObserved = false;
    bool includeMapped = false;
    bool sdkEntered = false;
    bool endifObserved = false;
    bool sealed = false;
  };
  std::vector<ProfilerHasIncludeObservation> profilerHasIncludeObservations;
  std::vector<ProfilerAvailabilityCandidate> profilerAvailabilityCandidates;
  std::map<std::string, unsigned> profilerMacroDefinitions;
  std::map<std::string, unsigned> profilerMacroUndefinitions;
  bool profilerAvailabilityControlModified = false;
  bool profilerAvailabilityPositionObserved = false;
  bool profilerAvailabilityProofFailed = false;
  bool isPhysicalCudaProfilerHeader(llvm::StringRef path,
                                    const clang::FileEntry *entry = nullptr);
  bool sealProfilerAvailabilityProof();
  bool isProvedProfilerAvailabilityToken(clang::SourceLocation location) const;
  bool cudaRuntimeApiBoundaryFailed = false;
  bool cudaRuntimeApiStrictControlModified = false;
  bool cudaRuntimeApiMvsControlModified = false;
  clang::SourceLocation cudaRuntimeApiSdkIdentityFailure;
  std::set<unsigned> cudaRuntimeApiSdkFileIds;
  std::set<unsigned> hostCudaRuntimeLiteralRootLines;
  std::set<std::string> cudaRuntimeApiSdkMacros;
  std::set<std::string> cudaRuntimeApiExternalMacroUses;
  // Caller-code observations of the SDK version identity constant. Admitted
  // only while every evaluated definition is the physically entered SDK
  // header's single identical integer literal; the target build must
  // re-provide exactly that literal (e.g. -DCUDART_VERSION=<literal>).
  std::map<std::string, std::string> cudaRuntimeApiSdkVersionMacroValues;
  std::string cudaRuntimeApiSdkVersionMacroConflict;
  std::string requiredTargetRuntimeVersion;
  struct RuntimeCgMacroObservation {
    std::string name;
    clang::FileID file;
    clang::SourceLocation location;
  };
  std::vector<RuntimeCgMacroObservation> cudaRuntimeApiCgMacroObservations;
  std::map<unsigned, bool> cudaRuntimeApiCompilerInputAtExpansion;
  std::map<std::string, std::set<std::string>> cudaRuntimeApiRetainedMacroDependencies;
  std::set<std::string> cudaRuntimeApiRetainedPasteMacros;
  bool hasCudaCompatHeader = false;
  bool hasCudaCompatHeaderBeforeNvidiaHelper = false;
  bool needsDavC310TargetHeader = false;
  bool hasDavC310TargetHeader = false;
  bool hasDavC310SimdTargetHeader = false;
  bool hasCubCompatHeader = false;
  std::vector<ascify::CudaVec3MappedCubInclude> mappedCubIncludes;
  struct RedundantCubIncludeCandidate {
    clang::SourceLocation hashLocation;
    clang::SourceLocation filenameBegin;
    clang::SourceLocation filenameEnd;
    std::string resolvedPath;
  };
  std::vector<RedundantCubIncludeCandidate> redundantCubIncludeCandidates;
  bool pragmaOnce = false;
  clang::SourceLocation firstHeaderLoc;
  clang::SourceLocation firstCubCompatHeaderLoc;
  clang::SourceLocation pragmaOnceLoc;
  std::deque<clang::Token> rawTokenWindow;
  std::set<unsigned> loweredDeviceDoubleParamOffsets;
  std::set<unsigned> rewrittenCudaDefaultDim3Offsets;
  std::set<unsigned> rewrittenCudaHalf2DirectInitOffsets;
  std::set<unsigned> rewrittenCudaHalf2OperatorOffsets;
  std::set<unsigned> rewrittenGlobalAtomicOffsets;
  // CUDA Graph kernel-node bridge: kernels whose address was taken (one
  // emitted typed <<<>>> thunk each) and the already-rewritten cast sites.
  std::set<std::string> graphGlueKernels;
  std::set<unsigned> graphKernelHandleOffsets;
  std::set<const clang::DeclRefExpr *> graphKernelReferences;
  std::string graphGlueText;
  // Argument spans inside checkCudaErrors(...) that the cooperative-launch
  // rewrite turned into statement expressions; the closure's identifier
  // replacement coexists with them (same coexistence contract as the proven
  // max-callee exemption).
  std::vector<SemanticRewriteRange> cooperativeLaunchStatementRanges;
  // CDP emulation: device-side <<<>>> launches are queued for host replay.
  std::map<const clang::FunctionDecl *, unsigned> cdpKernelIds_;
  bool cdpUsed = false;
  bool needsDevicePrintf = false;
  std::set<const clang::FunctionDecl *> cdpAbiTailedKernels_;
  std::set<unsigned> rewrittenDeviceMemoryOffsets;
  std::set<unsigned> rewrittenIntegerIntrinsicArgumentOffsets;
  std::set<unsigned> rewrittenCudaSmDiagnosticOffsets;
  std::set<unsigned> rewrittenKernelAttributeOffsets;
  std::set<const clang::VarDecl *> provenKernelAttributeObjects;
  std::set<unsigned> rewrittenWarpAddReductionOffsets;
  std::set<unsigned> taggedCanonicalReducerOffsets;
  std::set<std::string> rowwiseSimdMacrosEverDefined;
  std::set<unsigned> rowwiseSimdRawScannedFiles;
  std::string rowwiseSimdRawConflictingDeclaration;
  static constexpr std::size_t kRawTokenWindowCap = 128;
  // Rewrite mapped CUDA API names within a string literal.
  void RewriteString(StringRef s, clang::SourceLocation start);
  // Replace a CUDA identifier with its mapped Ascend spelling, if applicable.
  // Returns true if the raw lexer was advanced past rewritten text; the caller must not
  // call LexFromRawLexer for the current token again.
  bool RewriteToken(clang::Lexer &rawLex, clang::Token &tok);
  bool isInSemanticRewriteRange(clang::SourceLocation loc);
  bool isInNvidiaSampleHelperMacroRange(clang::SourceLocation loc);
  bool hasUnsupportedNvidiaSampleHelperDeclarationUse();
  void proveNvidiaSampleOpenMPParallelPragmas();
  void rewriteProvenNvidiaSampleHelperMacros();
  void auditRawNvidiaSampleHelperToken(const clang::Token &token);
  void recordInactiveNvidiaSampleHelperBranch(
      clang::SourceLocation loc, const clang::Token &name,
      const clang::MacroDefinition &definition);
  void proveSkippedNvidiaSampleHelperBranch(
      clang::SourceRange range, clang::SourceLocation endifLocation);
  void auditRawPublishedCompatTokensInFile(clang::FileID file);
  void auditActiveAscifyCudaCompatMacrosAtInsertion();
  void observeCudaRuntimeApiMacroUse(const clang::Token &token,
                                    const clang::MacroDefinition &definition);
  bool auditCudaRuntimeApiSurface(bool includeRecords = true);
  bool auditCudaRuntimeApiRecords(bool textureOnly);
  bool auditCudaProfilerApiSurface();
  bool rewriteUnsupportedCudaSmAttribute(const mat::MatchFinder::MatchResult &Result);
  void auditExternalNvidiaSampleHelperPreprocessorUse(
      clang::SourceLocation location,
      const clang::Token &macroNameToken,
      llvm::StringRef directive);
  void auditSkippedNvidiaSampleHelperElifDirective(
      clang::SourceLocation location,
      clang::SourceRange conditionRange,
      llvm::StringRef directive);
  void auditFrozenNvidiaSampleHelperMacroDependency(
      clang::SourceLocation useLocation,
      const clang::Token &macroNameToken,
      const clang::MacroDefinition &definition,
      llvm::StringRef useKind);
  bool isDirectFrozenFunctionsImageProviderInstance(
      clang::SourceLocation imageLocation);
  bool admitFrozenHelperMaxFallback(const clang::Token &macroNameToken);
  bool ownedPreservedMaxLocation(clang::SourceLocation location);
  bool ownedNttpVoidCallLocation(clang::SourceLocation location);
  bool recordPreservedMaxFallback(const clang::Token &macroNameToken,
                                  const clang::MacroDefinition &definition);
  bool recordPreservedMaxDefinition(const clang::Token &macroNameToken);
  bool admitPreservedMaxExpansion(const clang::Token &macroNameToken,
                                  const clang::MacroDefinition &definition,
                                  clang::SourceRange range,
                                  const clang::MacroArgs *arguments);
  void auditRawPreservedMaxTokens(clang::FileID file);
  bool provePreservedMaxFinalState();
  void finalizeNvidiaSampleHelperClosure();
  // Calculate str's SourceLocation in SourceRange sr
  clang::SourceLocation GetSubstrLocation(const std::string &str, const clang::SourceRange &sr);

public:
  explicit AscifyAction(
      ct::Replacements *replacements,
      LocalHeaderRewriteContext *context,
      const ascify::FrontendCompatibilityConfig& compatibility,
      const ascify::HostCxxRootInputWitness *hostInput = nullptr,
      const ascify::HostCxxRootInputWitness *unmodifiedInput = nullptr):
    clang::ASTFrontendAction(),
    replacements(replacements),
    localHeaderContext(context),
    hostRootInput(hostInput),
    unmodifiedHostInput(unmodifiedInput),
    frontendCompatibility(compatibility) {}
  // MatchCallback listeners
  bool lowerCudaGlobalScalarDoubleParam(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaDefaultDim3(const mat::MatchFinder::MatchResult &Result);
  std::set<unsigned> registeredCudaSymbolOffsets;
  std::set<unsigned> requiredAtomicSymbolOffsets;
  bool registerCudaDeviceSymbol(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaHalf2DirectInit(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaHalf2Operator(const mat::MatchFinder::MatchResult &Result);
  bool rewriteFrontendHostMath(const mat::MatchFinder::MatchResult &Result);
  bool preserveHostStandardMathCall(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaFloatFrexp(const mat::MatchFinder::MatchResult &Result);
  std::set<unsigned> rewrittenCudaFloatFrexpOffsets;
  bool rewriteProvenGenericAtomicExchCall(const clang::ast_matchers::MatchFinder::MatchResult &Result);
  bool rewriteProvenGenericAtomicMaxCall(const clang::ast_matchers::MatchFinder::MatchResult &Result);
  bool rewriteDeviceCdpLaunch(const mat::MatchFinder::MatchResult &Result);
  bool rewriteDeviceCdpStreamCall(const mat::MatchFinder::MatchResult &Result);
  bool rewriteDeviceStructFieldAtomic(const mat::MatchFinder::MatchResult &Result);
  bool rewriteDeviceCdpRuntimeCall(const mat::MatchFinder::MatchResult &Result);
  bool rewriteDeviceMixedFloatDoubleDivision(
      const mat::MatchFinder::MatchResult &Result);
  bool rewriteDeviceStdMove(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaLaunchCooperativeKernel(const clang::ast_matchers::MatchFinder::MatchResult &Result);
  bool rewriteCudaGraphKernelHandle(const clang::ast_matchers::MatchFinder::MatchResult &Result);
  bool rewriteDeviceWideningFloatCast(const clang::ast_matchers::MatchFinder::MatchResult &Result);
  bool rewriteProvenGenericAtomicAddCall(
      const mat::MatchFinder::MatchResult &Result);
  bool rewriteProvenGlobalAtomicCall(
      const mat::MatchFinder::MatchResult &Result);
  bool rewriteProvenDeviceMemoryCall(
      const mat::MatchFinder::MatchResult &Result);
  bool preserveCudaIntegerIntrinsicArgumentConversion(
      const mat::MatchFinder::MatchResult &Result);
  bool rewriteProvenKernelAttributeCall(
      const mat::MatchFinder::MatchResult &Result);
  bool auditKernelAttributeObservations();
  bool rewriteCudaLaneIdAsm(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCudaPackedSadAsm(const mat::MatchFinder::MatchResult &Result);
  void recordCudaAttributeGuard(clang::SourceLocation location,
                                const clang::Token &name,
                                const clang::MacroDefinition &definition);
  void registerDriverKernel(const clang::FunctionDecl *function);
  void proveCudaAttributeGuard(const mat::MatchFinder::MatchResult &result);
  void finalizeCudaAttributeGuards();
  void specializeGridConstantParameters(const clang::FunctionDecl *function);
  bool rewriteCudaSmDiagnostic(const mat::MatchFinder::MatchResult &Result);
  bool rewriteCanonicalWarpAddReduction(
      const mat::MatchFinder::MatchResult &Result);
  bool tagCanonicalBinaryReducer(
      const mat::MatchFinder::MatchResult &Result);
  bool cudaDeviceFuncCall(const mat::MatchFinder::MatchResult &Result);
  bool cudaHostFuncCall(const mat::MatchFinder::MatchResult &Result);
  bool cudaOverloadedHostFuncCall(const mat::MatchFinder::MatchResult &Result);
  bool cubNamespacePrefix(const mat::MatchFinder::MatchResult &Result);
  bool cubFunctionTemplateDecl(const mat::MatchFinder::MatchResult &Result);
  bool cubUsingNamespaceDecl(const mat::MatchFinder::MatchResult &Result);
  bool half2Member(const mat::MatchFinder::MatchResult &Result);
  bool dataTypeSelection(const mat::MatchFinder::MatchResult &Result);

  // Record the include-search characteristic at file entry. This is kept
  // separate from SourceManager::isInSystemHeader(), whose current value can
  // be changed later by #pragma clang/GCC system_header.
  void FileChanged(clang::SourceLocation location,
                   clang::PPCallbacks::FileChangeReason reason,
                   clang::SrcMgr::CharacteristicKind fileType);
  void FileSkipped(const clang::FileEntry& skippedFile,
                   const clang::Token& filenameToken,
                   StringRef resolvedPath);

  // Called by the preprocessor for each include directive during the non-raw lexing pass.
  void InclusionDirective(clang::SourceLocation hash_loc,
                          const clang::Token &include_token,
                          StringRef file_name,
                          bool is_angled,
                          clang::CharSourceRange filename_range,
                          StringRef resolved_file_name,
                          StringRef search_path,
                          StringRef relative_path,
                          const clang::Module *imported);
  // Called by the preprocessor for each pragma directive during the non-raw lexing pass.
  void PragmaDirective(clang::SourceLocation Loc, clang::PragmaIntroducerKind Introducer);
  void PragmaDiagnostic();
  void finalizePendingNvidiaSampleHelperPragma();
  // Called by the preprocessor for each ifndef directive during the non-raw lexing pass.
  // Found ifndef will be used in EndSourceFileAction() for catching include guard controlling macro.
  void Ifndef(clang::SourceLocation Loc, const clang::Token &MacroNameTok, const clang::MacroDefinition &MD);
  void Ifdef(clang::SourceLocation Loc, const clang::Token &MacroNameTok,
             const clang::MacroDefinition &MD);
  void Elifdef(clang::SourceLocation Loc,
               const clang::Token &MacroNameTok,
               const clang::MacroDefinition &MD,
               llvm::StringRef directive);
  void ElifdefSkipped(clang::SourceLocation Loc,
                      clang::SourceRange ConditionRange,
                      llvm::StringRef directive);
  void ConditionalDirectiveEntered();
  void ConditionalDirectiveEnded();
  void HasInclude(clang::SourceLocation location, llvm::StringRef filename,
                  bool angled, const clang::FileEntry *entry,
                  llvm::StringRef resolvedPath);
  void If(clang::SourceLocation location, clang::SourceRange condition,
          clang::PPCallbacks::ConditionValueKind value);
  void Else(clang::SourceLocation location, clang::SourceLocation ifLocation);
  void Endif(clang::SourceLocation location, clang::SourceLocation ifLocation);
  void Defined(const clang::Token &MacroNameTok,
               const clang::MacroDefinition &MD,
               clang::SourceRange Range);
  void MacroUndefined(const clang::Token &MacroNameTok,
                      const clang::MacroDefinition &MD);
  void MacroDefined(const clang::Token &MacroNameTok);
  // Rewrite only macro expansions whose definition comes from a recognized
  // NVIDIA cuda-samples helper_cuda.h. User macros with the same spelling are
  // intentionally outside this callback's admitted set.
  void MacroExpands(const clang::Token &MacroNameTok,
                    const clang::MacroDefinition &MD,
                    clang::SourceRange Range,
                    const clang::MacroArgs *Args);
  //
  void AddSkippedSourceRange(clang::SourceRange Range,
                             clang::SourceLocation EndifLoc);

protected:
  // Add a Replacement for the current file. These will all be applied after executing the FrontendAction.
  bool insertReplacement(const ct::Replacement &rep,
                         const clang::FullSourceLoc &fullSL);
  bool insertSemanticReplacement(const ct::Replacement &rep,
                                 const clang::FullSourceLoc &fullSL,
                                 clang::SourceLocation begin,
                                 clang::SourceLocation end);
  // FrontendAction entry point.
  void ExecuteAction() override;
  // Callback before starting processing a single input; used by ascify-clang for setting Preprocessor options.
  bool BeginInvocation(clang::CompilerInstance &CI) override;
  // Called at the start of each new file to process.
  void EndSourceFileAction() override;
  // MatchCallback API entry point. Called by the AST visitor while searching the AST for things we registered an interest for.
  void run(const mat::MatchFinder::MatchResult &Result) override;
  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance &CI, StringRef InFile) override;
  void FindAndReplace(StringRef name, clang::SourceLocation sl, const std::map<StringRef, dppCounter> &repMap, bool bReplace = true);
};
