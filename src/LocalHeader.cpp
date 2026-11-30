#include "LocalHeader.h"
#include "StandaloneDeviceTarget.h"

#include <algorithm>
#include <cstdint>
#include <regex>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "ArgParse.h"
#include "LLVMCompat.h"
#if LLVM_VERSION_MAJOR >= 13
#include "llvm/Support/SHA256.h"
#endif

using namespace clang;
using namespace clang::tooling;
using namespace llvm;

namespace fs = std::filesystem;

namespace {

std::string pathString(const fs::path &path) {
  return path.lexically_normal().generic_string();
}

bool readFile(const std::string &path, std::string &out) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return false;
  out = buffer.get()->getBuffer().str();
  return true;
}

std::string inputSha256(llvm::StringRef contents) {
#if LLVM_VERSION_MAJOR >= 13
  llvm::SHA256 digest;
  digest.update(contents);
  const auto bytes = digest.final();
  static const char hex[] = "0123456789abcdef";
  std::string result;
  for (const auto byte : bytes) {
    const unsigned value = static_cast<unsigned char>(byte);
    result += hex[value >> 4];
    result += hex[value & 15];
  }
  return result;
#else
  return {};
#endif
}

std::string lineFilename(const std::string &path) {
  std::string escaped;
  for (const char c : path) {
    if (c == '\\' || c == '"') escaped += '\\';
    escaped += c;
  }
  return escaped;
}

bool existsAndIsRegular(const std::string &path) {
  std::error_code ec;
  return fs::is_regular_file(fs::path(path), ec) && !ec;
}

bool isSymlink(const std::string &path) {
  std::error_code ec;
  return fs::is_symlink(fs::path(path), ec) && !ec;
}

bool existsAndIsNonemptyRegular(const std::string &path) {
  std::error_code ec;
  return fs::is_regular_file(fs::path(path), ec) && !ec &&
         fs::file_size(fs::path(path), ec) > 0 && !ec;
}

bool writeManifest(const std::string &path,
                   const LocalHeaderClosurePlan &plan,
                   const std::vector<std::pair<std::string,std::string>>& deviceArtifacts = {}) {
  std::error_code ec;
  llvm::raw_fd_ostream out(path, ec);
  if (ec)
    return false;
  out << "schema=1\n";
  out << "root_source=" << plan.rootSourcePath() << "\n";
  out << "root_artifact=" << plan.rootArtifactPath() << "\n";
  for (const auto &node : plan.nodes()) {
    out << "header=" << node.sourcePath << "\t" << node.artifactPath
        << "\n";
  }
  for (const auto &entry : plan.kernelThreadBoundPolicies()) {
    const auto &policy = entry.second;
    const auto artifact = plan.kernelThreadBoundArtifacts().find(entry.first);
    if (artifact == plan.kernelThreadBoundArtifacts().end()) return false;
    out << "kernel_thread_bound_policy=" << policy.sourcePath << "\t"
        << policy.sourceSha256 << "\t" << policy.sourceBytes << "\t"
        << policy.declarationOffset << "\t" << policy.qualifierOffset << "\t"
        << policy.kernelName << "\t" << policy.maximum << "\t"
        << policy.artifactPath << "\t" << artifact->second << "\n";
  }
  if (!plan.contextInlines().empty()) {
    const auto &proof = plan.contextEvidence();
    out << "context_proof=expanded-tokens-and-final-macros-v1\n";
    out << "context_standard_preprocessing=1\n";
    out << "context_tokens_sha256=" << proof.tokenSha256 << "\n";
    out << "context_macros_sha256=" << proof.macroSha256 << "\n";
    out << "context_pragma_events_sha256=" << proof.pragmaSha256 << "\n";
    if (!proof.dynamicWarpSdkTuple.empty())
      out << "context_dynamic_warp_sdk_tuple=" << proof.dynamicWarpSdkTuple << "\n";
    for (const auto &item : plan.contextInlines()) {
      const auto once = proof.contextOnceLineOffsets.find(item.sourcePath);
      if (once != proof.contextOnceLineOffsets.end())
        for (const auto offset : once->second)
          out << "context_once_line=" << item.sourcePath << "\t" << offset << "\n";
    }
    for (const auto &input : proof.fileSha256)
      out << "context_input=" << input.first << "\t" << input.second << "\n";
    for (const auto &binding : proof.pathBindings)
      out << "context_path_binding=" << binding.first << "\t" << binding.second << "\n";
    for (const auto &edge : proof.originalEdges)
      out << "context_original_edge=" << edge.parentSourcePath << "\t"
          << edge.childSourcePath << "\t" << edge.sourceOffset << "\t"
          << edge.originalSpelling << "\n";
    for (const auto &edge : proof.originalEdges)
      if (edge.physicallySkipped)
        out << "context_skipped_edge=" << edge.parentSourcePath << "\t"
            << edge.childSourcePath << "\t" << edge.sourceOffset << "\t"
            << edge.filenameOffset << "\n";
    for (const auto &item : plan.contextInlines())
      out << "context_inline=" << item.sourcePath << "\t" << item.sourceSha256
          << "\t" << item.includeOffset << "\n";
  }
  for (const auto& artifact : deviceArtifacts)
    out << "device_artifact=" << artifact.first << "\t" << artifact.second << "\n";
  out.close();
  return !out.has_error();
}

bool ownedBundle(const std::string &path) {
  if (isSymlink(path))
    return false;
  const fs::path marker = fs::path(path) / ".ascify-local-closure";
  if (isSymlink(pathString(marker)) ||
      !existsAndIsRegular(pathString(marker)))
    return false;
  std::string content;
  if (!readFile(pathString(marker), content) || content.rfind("schema=1\n", 0) != 0)
    return false;
  // Device executable artifacts remain part of the same owned transaction.
  // A marker alone cannot bless a foreign or changed .ascify-device tree.
  const fs::path device = fs::path(path) / ".ascify-device";
  std::error_code ec;
  const auto deviceStatus = fs::symlink_status(device, ec);
  const bool haveDevice = !ec && deviceStatus.type() != fs::file_type::not_found;
  if (ec && ec != std::errc::no_such_file_or_directory) return false;
  std::map<std::string,std::string> expected;
  std::istringstream lines(content); std::string line;
  while (std::getline(lines,line)) {
    if (line.rfind("device_artifact=",0) != 0) continue;
    const auto tab = line.find('\t');
    if (tab == std::string::npos) return false;
    const auto relative = line.substr(16,tab-16), digest = line.substr(tab+1);
    const fs::path entry(relative);
    if (relative.rfind(".ascify-device/",0) != 0 || entry.is_absolute() ||
        entry.lexically_normal().generic_string() != relative ||
        digest.size()!=64 || !std::all_of(digest.begin(),digest.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}) ||
        !expected.emplace(relative,digest).second) return false;
    for (const auto& part : entry) if (part=="..") return false;
  }
  if (!haveDevice) return expected.empty();
  if (fs::is_symlink(deviceStatus) || !fs::is_directory(deviceStatus) || expected.empty()) return false;
  std::set<std::string> observed; ec.clear();
  for (fs::recursive_directory_iterator it(device,ec),end;!ec&&it!=end;it.increment(ec)) {
    if (it->is_symlink(ec)) return false;
    if (it->is_directory(ec)) continue;
    if (!it->is_regular_file(ec)) return false;
    const auto relative=it->path().lexically_relative(path).generic_string();
    const auto found=expected.find(relative); std::string bytes;
    if (found==expected.end() || !readFile(pathString(it->path()),bytes) || inputSha256(bytes)!=found->second) return false;
    observed.insert(relative);
  }
  return !ec && observed.size()==expected.size();
}

bool inspectPath(const std::string &path,
                 bool &exists,
                 fs::file_status &status,
                 std::string &diagnostic) {
  std::error_code ec;
  status = fs::symlink_status(fs::path(path), ec);
  if (ec == std::errc::no_such_file_or_directory ||
      ec == std::errc::not_a_directory) {
    exists = false;
    return true;
  }
  if (ec) {
    diagnostic = ec.message() + ": inspecting " + path;
    return false;
  }
  exists = status.type() != fs::file_type::not_found;
  return true;
}

bool renameChecked(const std::string &from,
                   const std::string &to,
                   const std::string &operation,
                   std::string &diagnostic) {
  std::error_code ec;
  fs::rename(fs::path(from), fs::path(to), ec);
  if (!ec)
    return true;
  diagnostic = ec.message() + ": " + operation + " (" + from + " -> " +
               to + ")";
  return false;
}

bool removeExactChecked(const std::string &path,
                        const std::string &operation,
                        std::string &diagnostic) {
  bool exists = false;
  fs::file_status status;
  if (!inspectPath(path, exists, status, diagnostic))
    return false;
  if (!exists)
    return true;

  std::error_code ec;
  if (fs::is_directory(status) && !fs::is_symlink(status)) {
    const std::uintmax_t removed = fs::remove_all(fs::path(path), ec);
    if (!ec && removed != static_cast<std::uintmax_t>(-1))
      return true;
  } else {
    const bool removed = fs::remove(fs::path(path), ec);
    if (!ec && removed)
      return true;
  }
  diagnostic = (ec ? ec.message() : "path was not removed") + ": " +
               operation + " (" + path + ")";
  return false;
}

bool moveAside(const std::string &path,
               std::string &backup,
               std::string &diagnostic) {
  bool pathExists = false;
  fs::file_status pathStatus;
  if (!inspectPath(path, pathExists, pathStatus, diagnostic))
    return false;
  if (!pathExists) {
    backup.clear();
    return true;
  }
  backup = path + ".ascify-backup";
  bool backupExists = false;
  fs::file_status backupStatus;
  if (!inspectPath(backup, backupExists, backupStatus, diagnostic))
    return false;
  if (backupExists) {
    diagnostic = "stale transaction backup exists: " + backup;
    return false;
  }
  return renameChecked(path, backup, "moving published artifact aside",
                       diagnostic);
}

bool retryRollbackRemove(const std::string &path,
                         std::string &diagnostic) {
  std::string firstError;
  if (removeExactChecked(path, "removing partially published artifact",
                         firstError))
    return true;
  llvm::errs() << sAscify << sError << "Rollback remove failed once; retrying: "
               << firstError << "\n";
  std::string retryError;
  if (removeExactChecked(path, "retrying partial-artifact removal",
                         retryError)) {
    llvm::errs() << sAscify
                 << "Rollback remove recovered after a checked retry\n";
    return true;
  }
  diagnostic = firstError + "; retry failed: " + retryError;
  return false;
}

bool retryRollbackRename(const std::string &backup,
                         const std::string &path,
                         std::string &diagnostic) {
  std::string firstError;
  if (renameChecked(backup, path, "restoring transaction backup", firstError))
    return true;
  llvm::errs() << sAscify << sError << "Rollback rename failed once; retrying: "
               << firstError << "\n";
  std::string retryError;
  if (renameChecked(backup, path, "retrying transaction-backup restore",
                    retryError)) {
    llvm::errs() << sAscify
                 << "Rollback rename recovered after a checked retry\n";
    return true;
  }
  diagnostic = firstError + "; retry failed: " + retryError;
  return false;
}

bool restoreBackup(const std::string &path,
                   const std::string &backup,
                   std::string &diagnostic) {
  if (!retryRollbackRemove(path, diagnostic))
    return false;
  if (backup.empty())
    return true;
  if (!retryRollbackRename(backup, path, diagnostic))
    return false;

  bool restoredExists = false;
  fs::file_status restoredStatus;
  if (!inspectPath(path, restoredExists, restoredStatus, diagnostic))
    return false;
  bool backupExists = false;
  fs::file_status backupStatus;
  if (!inspectPath(backup, backupExists, backupStatus, diagnostic))
    return false;
  if (!restoredExists || backupExists) {
    diagnostic = "rollback identity check failed for " + path;
    return false;
  }
  return true;
}

bool removeBackup(const std::string &backup, std::string &diagnostic) {
  if (backup.empty())
    return true;
  return removeExactChecked(backup, "removing committed transaction backup",
                            diagnostic);
}

bool reportRollback(const std::string &rootArtifact,
                    const std::string &rootBackup,
                    const std::string &bundleArtifact,
                    const std::string &bundleBackup) {
  std::string bundleError;
  const bool bundleRestored =
      restoreBackup(bundleArtifact, bundleBackup, bundleError);
  std::string rootError;
  const bool rootRestored = restoreBackup(rootArtifact, rootBackup, rootError);
  if (!bundleRestored)
    llvm::errs() << sAscify << sError
                 << "Local-header bundle rollback failed: " << bundleError
                 << "\n";
  if (!rootRestored)
    llvm::errs() << sAscify << sError
                 << "Local-header root rollback failed: " << rootError << "\n";
  return bundleRestored && rootRestored;
}

bool publishClosure(const std::string &stagedRoot,
                    const std::string &stagedBundle,
                    const std::string &rootArtifact,
                    const std::string &bundleArtifact,
                    bool hasHeaders) {
  std::string rootBackup;
  std::string bundleBackup;
  const bool replaceExistingOwnedBundle = ownedBundle(bundleArtifact);
  std::string operationError;

  bool rootExists = false;
  fs::file_status rootStatus;
  if (!inspectPath(rootArtifact, rootExists, rootStatus, operationError)) {
    llvm::errs() << sAscify << sError << operationError << "\n";
    return false;
  }

  if (rootExists &&
      (fs::is_symlink(rootStatus) || fs::is_directory(rootStatus))) {
    llvm::errs() << sAscify << sError
                 << "Refusing to replace a symlink or directory as root "
                    "output: "
                 << rootArtifact << "\n";
    return false;
  }

  bool bundleExists = false;
  fs::file_status bundleStatus;
  if (!inspectPath(bundleArtifact, bundleExists, bundleStatus,
                   operationError)) {
    llvm::errs() << sAscify << sError << operationError << "\n";
    return false;
  }
  if (hasHeaders && bundleExists && !replaceExistingOwnedBundle) {
    llvm::errs() << sAscify << sError
                 << "Refusing to replace unowned local-header bundle: "
                 << bundleArtifact << "\n";
    return false;
  }
  if ((hasHeaders || replaceExistingOwnedBundle) &&
      !moveAside(bundleArtifact, bundleBackup, operationError)) {
    llvm::errs() << sAscify << sError
                 << "Cannot stage existing local-header bundle: "
                 << bundleArtifact << ": " << operationError << "\n";
    return false;
  }
  if (!moveAside(rootArtifact, rootBackup, operationError)) {
    std::string rollbackError;
    if (!restoreBackup(bundleArtifact, bundleBackup, rollbackError))
      llvm::errs() << sAscify << sError
                   << "Local-header bundle rollback failed: " << rollbackError
                   << "\n";
    llvm::errs() << sAscify << sError
                 << "Cannot stage existing root output: " << rootArtifact
                 << ": " << operationError << "\n";
    return false;
  }

  if (hasHeaders) {
    if (!renameChecked(stagedBundle, bundleArtifact,
                       "publishing local-header bundle", operationError)) {
      reportRollback(rootArtifact, rootBackup, bundleArtifact, bundleBackup);
      llvm::errs() << sAscify << sError << operationError << "\n";
      return false;
    }
  }

  if (!renameChecked(stagedRoot, rootArtifact, "publishing root output",
                     operationError)) {
    reportRollback(rootArtifact, rootBackup, bundleArtifact, bundleBackup);
    llvm::errs() << sAscify << sError << operationError << "\n";
    return false;
  }

  std::string cleanupError;
  if (!removeBackup(rootBackup, cleanupError)) {
    llvm::errs() << sAscify << sError
                 << "Published root output but could not remove its checked "
                    "transaction backup: "
                 << cleanupError << "\n";
    return false;
  }
  if (!removeBackup(bundleBackup, cleanupError)) {
    llvm::errs() << sAscify << sError
                 << "Published local-header closure but could not remove its "
                    "checked transaction backup: "
                 << cleanupError << "\n";
    return false;
  }
  return true;
}

}  // namespace

LocalHeaderClosurePlan::LocalHeaderClosurePlan(
    const std::string &rootSourcePath,
    const std::string &rootArtifactPath,
    const std::string &bundlePath,
    LocalHeaderClosureMode mode)
    : rootSourcePath_(canonicalExisting(rootSourcePath)),
      rootArtifactLexicalPath_(absoluteNormalized(rootArtifactPath)),
      bundleLexicalPath_(absoluteNormalized(bundlePath)),
      rootArtifactPath_(weaklyCanonical(rootArtifactPath)),
      bundlePath_(weaklyCanonical(bundlePath)),
      mode_(mode) {
  if (rootSourcePath_.empty()) {
    fail("cannot canonicalize root source");
    return;
  }
  if (rootArtifactLexicalPath_.empty() || bundleLexicalPath_.empty() ||
      rootArtifactPath_.empty() || bundlePath_.empty()) {
    fail("cannot weakly canonicalize local-header artifact paths");
    return;
  }
  dependencySources_.insert(rootSourcePath_);

  std::vector<std::string> candidates;
  candidates.push_back(pathString(fs::path(rootSourcePath_).parent_path()));
  for (const std::string &includeDir : IncludeDirs)
    candidates.push_back(includeDir);

  unsigned nextId = 0;
  std::set<std::string> seen;
  for (const std::string &candidate : candidates) {
    const std::string canonical = canonicalExisting(candidate);
    if (canonical.empty() || !seen.insert(canonical).second)
      continue;
    roots_.push_back({canonical, nextId++});
  }

  for (const std::string &excluded :
       std::vector<std::string>{CudaPath.getValue(),
                                ClangResourceDir.getValue()}) {
    const std::string canonical = canonicalExisting(excluded);
    if (!canonical.empty())
      excludedRoots_.push_back(canonical);
  }
}

std::string LocalHeaderClosurePlan::canonicalExisting(
    const std::string &path) const {
  if (path.empty())
    return {};
  std::error_code ec;
  const fs::path canonical = fs::canonical(fs::path(path), ec);
  if (ec)
    return {};
  return pathString(canonical);
}

std::string LocalHeaderClosurePlan::weaklyCanonical(
    const std::string &path) const {
  if (path.empty())
    return {};
  std::error_code ec;
  const fs::path absolute = fs::absolute(fs::path(path), ec);
  if (ec)
    return {};
  const fs::path canonical = fs::weakly_canonical(absolute, ec);
  if (ec)
    return {};
  return pathString(canonical);
}

std::string LocalHeaderClosurePlan::absoluteNormalized(
    const std::string &path) const {
  if (path.empty())
    return {};
  std::error_code ec;
  const fs::path absolute = fs::absolute(fs::path(path), ec);
  if (ec)
    return {};
  return pathString(absolute);
}

bool LocalHeaderClosurePlan::isWithin(const std::string &path,
                                      const std::string &root) const {
  std::error_code ec;
  const fs::path relative = fs::relative(fs::path(path), fs::path(root), ec);
  if (ec || relative.is_absolute())
    return false;
  if (relative.empty() || relative == ".")
    return true;
  for (const auto &part : relative) {
    if (part == "..")
      return false;
  }
  return true;
}

bool LocalHeaderClosurePlan::isExcluded(const std::string &path) const {
  for (const std::string &root : excludedRoots_) {
    if (isWithin(path, root))
      return true;
  }
  return false;
}

bool LocalHeaderClosurePlan::findEligibleRoot(
    const std::string &path,
    EligibleRoot &selected,
    std::string &relative) const {
  bool found = false;
  std::size_t longest = 0;
  for (const EligibleRoot &candidate : roots_) {
    if (!isWithin(path, candidate.canonicalPath))
      continue;
    if (!found || candidate.canonicalPath.size() > longest ||
        (candidate.canonicalPath.size() == longest &&
         candidate.id < selected.id)) {
      found = true;
      longest = candidate.canonicalPath.size();
      selected = candidate;
    }
  }
  if (!found)
    return false;

  std::error_code ec;
  const fs::path rel = fs::relative(fs::path(path),
                                    fs::path(selected.canonicalPath), ec);
  if (ec || rel.empty() || rel.is_absolute())
    return false;
  for (const auto &part : rel) {
    if (part == "..")
      return false;
  }
  relative = pathString(rel);
  return true;
}

std::string LocalHeaderClosurePlan::makeArtifactPath(
    const EligibleRoot &root,
    const std::string &relative) const {
  fs::path artifact = fs::path(bundlePath_) /
                      ("r" + std::to_string(root.id)) /
                      fs::path(relative);
  artifact += ".dpp";
  return pathString(artifact);
}

std::string LocalHeaderClosurePlan::makeRelativeInclude(
    const std::string &parentArtifact,
    const std::string &childArtifact) const {
  std::error_code ec;
  const fs::path relative = fs::relative(
      fs::path(childArtifact), fs::path(parentArtifact).parent_path(), ec);
  if (ec || relative.empty() || relative.is_absolute())
    return {};
  return pathString(relative);
}

bool LocalHeaderClosurePlan::endsWithDpp(const std::string &path) const {
  constexpr const char suffix[] = ".dpp";
  return path.size() >= sizeof(suffix) - 1 &&
         path.compare(path.size() - (sizeof(suffix) - 1),
                      sizeof(suffix) - 1, suffix) == 0;
}

LocalHeaderIncludeDecision LocalHeaderClosurePlan::observeInclude(
    const std::string &parentSourcePath,
    const std::string &parentArtifactPath,
    unsigned parentDepth,
    unsigned sourceOffset,
    const std::string &originalSpelling,
    const std::string &resolvedPath,
    bool isAngled,
    bool isLiteral,
    unsigned resumeLine,
    const std::string &resumeFile) {
  LocalHeaderIncludeDecision decision;
  if (mode_ == LocalHeaderClosureMode::Disabled)
    return decision;

  std::string canonical;
  if (!resolvedPath.empty()) {
    canonical = canonicalExisting(resolvedPath);
    if (!canonical.empty())
      dependencySources_.insert(canonical);
  }
  if (isAngled) {
    ++stats_.angleEdgesIgnored;
    return decision;
  }
  if (!isLiteral) {
    ++stats_.unsupportedMacroIncludes;
    if (mode_ == LocalHeaderClosureMode::Recursive) {
      fail("macro-produced quoted include cannot form a strict recursive closure");
      decision.fatal = true;
      decision.diagnostic = failureReason_;
    }
    return decision;
  }

  ++stats_.quotedLiteralEdgesSeen;
  if (endsWithDpp(originalSpelling)) {
    ++stats_.alreadyTranslatedEdges;
    return decision;
  }
  if (resolvedPath.empty()) {
    ++stats_.missingRequiredEdges;
    fail("quoted local include has no resolved FileEntry: " +
         originalSpelling);
    decision.fatal = true;
    decision.diagnostic = failureReason_;
    return decision;
  }

  const fs::path lexical(originalSpelling);
  if (lexical.is_absolute()) {
    fail("absolute quoted include is not eligible: " + originalSpelling);
    decision.fatal = true;
    decision.diagnostic = failureReason_;
    return decision;
  }

  if (canonical.empty()) {
    ++stats_.missingRequiredEdges;
    fail("cannot canonicalize resolved quoted include: " + resolvedPath);
    decision.fatal = true;
    decision.diagnostic = failureReason_;
    return decision;
  }
  if (endsWithDpp(canonical)) {
    ++stats_.alreadyTranslatedEdges;
    return decision;
  }
  if (canonical == rootSourcePath_) {
    fail("a selected local header resolves back to the root input: " +
         originalSpelling);
    decision.fatal = true;
    decision.diagnostic = failureReason_;
    return decision;
  }
  if (isExcluded(canonical)) {
    ++stats_.externalQuotedEdges;
    return decision;
  }

  EligibleRoot root;
  std::string relative;
  if (!findEligibleRoot(canonical, root, relative)) {
    bool hasParentTraversal = false;
    for (const auto &part : lexical) {
      if (part == "..") {
        hasParentTraversal = true;
        break;
      }
    }
    bool lexicalInEligibleRoot = false;
    const fs::path lexicalCandidate =
        fs::path(parentSourcePath).parent_path() / lexical;
    std::error_code lexicalEc;
    if (fs::exists(lexicalCandidate, lexicalEc) && !lexicalEc) {
      const std::string lexicalAbsolute =
          absoluteNormalized(pathString(lexicalCandidate));
      for (const EligibleRoot &candidate : roots_) {
        if (isWithin(lexicalAbsolute, candidate.canonicalPath)) {
          lexicalInEligibleRoot = true;
          break;
        }
      }
    }
    if (hasParentTraversal || lexicalInEligibleRoot) {
      fail("quoted include resolves outside its eligible root: " +
           originalSpelling);
      decision.fatal = true;
      decision.diagnostic = failureReason_;
      return decision;
    }
    ++stats_.externalQuotedEdges;
    return decision;
  }

  auto found = nodeBySource_.find(canonical);
  const bool maySelect = parentDepth == 0 ||
                         mode_ == LocalHeaderClosureMode::Recursive;
  if (found == nodeBySource_.end() && !maySelect)
    return decision;

  std::size_t index = 0;
  if (found == nodeBySource_.end()) {
    LocalHeaderNode node;
    node.sourcePath = canonical;
    node.artifactPath = makeArtifactPath(root, relative);
    std::error_code relEc;
    node.artifactRelativePath = pathString(fs::relative(
        fs::path(node.artifactPath), fs::path(bundlePath_), relEc));
    if (relEc || node.artifactRelativePath.empty()) {
      fail("cannot allocate local-header artifact path for: " + canonical);
      decision.fatal = true;
      decision.diagnostic = failureReason_;
      return decision;
    }
    node.depth = parentDepth + 1;
    node.rootId = root.id;
    index = nodes_.size();
    nodes_.push_back(node);
    nodeBySource_[canonical] = index;
  } else {
    index = found->second;
    ++stats_.duplicateEdges;
    if (nodes_[index].state == LocalHeaderNodeState::Translating ||
        nodes_[index].depth <= parentDepth)
      ++stats_.cycleEdges;
  }

  const std::string relativeInclude = makeRelativeInclude(
      parentArtifactPath, nodes_[index].artifactPath);
  if (relativeInclude.empty()) {
    fail("cannot form relative include from artifact to: " +
         nodes_[index].artifactPath);
    decision.fatal = true;
    decision.diagnostic = failureReason_;
    return decision;
  }

  decision.redirect = true;
  decision.emittedSpelling = "\"" + relativeInclude + "\"";
  ++stats_.selectedIncludeEdges;
  if (parentDepth == 0)
    ++stats_.redirectedRootEdges;
  else
    ++stats_.redirectedHeaderEdges;
  edges_.push_back({canonicalExisting(parentSourcePath), originalSpelling,
                    canonical, decision.emittedSpelling, sourceOffset,
                    resumeLine, resumeFile});
  return decision;
}

bool LocalHeaderClosurePlan::isSelectedRootHeader(const std::string &path) const {
  const auto found = nodeBySource_.find(canonicalExisting(path));
  return found != nodeBySource_.end() && nodes_[found->second].depth == 1;
}

void LocalHeaderClosurePlan::requireInheritedHelperContext(const std::string &path) {
  if (mode_ == LocalHeaderClosureMode::Recursive && isSelectedRootHeader(path))
    inheritedHelperHeaders_.insert(canonicalExisting(path));
}

void LocalHeaderClosurePlan::requireInheritedSourceContext(const std::string &path) {
  if (mode_ == LocalHeaderClosureMode::Recursive && isSelectedRootHeader(path))
    inheritedSourceHeaders_.insert(canonicalExisting(path));
}

void LocalHeaderClosurePlan::retainContextEvidence(
    const LocalHeaderInputEvidence &evidence,
    const std::vector<LocalHeaderContextInline> &inlined) {
  contextEvidence_ = evidence;
  contextInlines_ = inlined;
  for (const auto &file : evidence.fileSha256)
    dependencySources_.insert(file.first);
}

bool LocalHeaderClosurePlan::verifyContextInputs() {
  if (!contextEvidence_.changedPathBinding.empty()) {
    fail("contextual input path binding changed during parse: " +
         contextEvidence_.changedPathBinding);
    return false;
  }
  for (const auto &binding : contextEvidence_.pathBindings) {
    if (canonicalExisting(binding.first) != binding.second) {
      fail("contextual input path binding changed: " + binding.first);
      return false;
    }
  }
  for (const auto &file : contextEvidence_.fileSha256) {
    std::string contents;
    if (canonicalExisting(file.first) != file.first ||
        !readFile(file.first, contents) || file.second.empty() ||
        inputSha256(contents) != file.second) {
      fail("contextual local-header input changed or cannot be verified: " + file.first);
      return false;
    }
  }
  for (const auto &provider : contextEvidence_.providerIdentities) {
    llvm::sys::fs::file_status status;
    const auto size = contextEvidence_.providerSizes.find(provider.first);
    if (size == contextEvidence_.providerSizes.end() ||
        llvm::sys::fs::status(provider.first, status) ||
        status.getUniqueID().getDevice() != provider.second.first ||
        status.getUniqueID().getFile() != provider.second.second ||
        status.getSize() != size->second) {
      fail("contextual original SDK provider identity changed: " + provider.first);
      return false;
    }
  }
  return !failed_;
}

bool LocalHeaderClosurePlan::nextDiscovered(std::size_t &index) const {
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (nodes_[i].state == LocalHeaderNodeState::Discovered) {
      index = i;
      return true;
    }
  }
  return false;
}

void LocalHeaderClosurePlan::markTranslating(std::size_t index) {
  nodes_.at(index).state = LocalHeaderNodeState::Translating;
}

void LocalHeaderClosurePlan::markStaged(std::size_t index) {
  nodes_.at(index).state = LocalHeaderNodeState::Staged;
}

void LocalHeaderClosurePlan::markFailed(std::size_t index,
                                        const std::string &reason) {
  nodes_.at(index).state = LocalHeaderNodeState::Failed;
  fail(reason);
}

void LocalHeaderClosurePlan::fail(const std::string &reason) {
  if (!failed_) {
    failed_ = true;
    failureReason_ = reason;
  }
}

bool LocalHeaderClosurePlan::validateArtifactIsolation(
    bool allowInplaceRootAlias) {
  struct ArtifactIdentity {
    const char *label;
    std::string path;
    bool directoryLike;
  };

  std::vector<ArtifactIdentity> artifacts = {
      {"root output", weaklyCanonical(rootArtifactLexicalPath_), false},
      {"local-header bundle", weaklyCanonical(bundleLexicalPath_), true},
      {"root backup",
       weaklyCanonical(rootArtifactLexicalPath_ + ".ascify-backup"), false},
      {"local-header bundle backup",
       weaklyCanonical(bundleLexicalPath_ + ".ascify-backup"), true},
  };
  for (const ArtifactIdentity &artifact : artifacts) {
    if (artifact.path.empty()) {
      fail(std::string("cannot weakly canonicalize ") + artifact.label);
      return false;
    }
  }

  for (std::size_t i = 0; i < artifacts.size(); ++i) {
    for (std::size_t j = i + 1; j < artifacts.size(); ++j) {
      const bool overlap =
          artifacts[i].path == artifacts[j].path ||
          (artifacts[i].directoryLike &&
           isWithin(artifacts[j].path, artifacts[i].path)) ||
          (artifacts[j].directoryLike &&
           isWithin(artifacts[i].path, artifacts[j].path));
      if (overlap) {
        fail(std::string(artifacts[i].label) + " aliases " +
             artifacts[j].label + ": " + artifacts[i].path);
        return false;
      }
    }
  }

  for (const ArtifactIdentity &artifact : artifacts) {
    for (const std::string &dependency : dependencySources_) {
      const bool explicitInplaceRoot =
          allowInplaceRootAlias &&
          std::string(artifact.label) == "root output" &&
          dependency == rootSourcePath_ && artifact.path == dependency;
      if (explicitInplaceRoot)
        continue;
      if (artifact.path == dependency ||
          (artifact.directoryLike && isWithin(dependency, artifact.path))) {
        fail(std::string(artifact.label) +
             " aliases or contains an input dependency: " + dependency);
        return false;
      }
    }
  }
  return true;
}

bool LocalHeaderClosurePlan::requireKernelThreadBoundPolicy(
    const LocalKernelThreadBoundPolicy &policy) {
  const auto found = nodeBySource_.find(policy.sourcePath);
  std::string bytes;
  if (failed_ || mode_ != LocalHeaderClosureMode::Recursive ||
      canonicalExisting(policy.sourcePath) != policy.sourcePath || found == nodeBySource_.end() ||
      nodes_[found->second].depth != 1 || policy.artifactPath != nodes_[found->second].artifactPath ||
      policy.maximum < 1 || policy.maximum > 2048 || policy.kernelName.empty() ||
      policy.qualifierOffset >= policy.sourceBytes || policy.declarationOffset >= policy.sourceBytes ||
      !readFile(policy.sourcePath, bytes) || bytes.size() != policy.sourceBytes ||
      policy.sourceSha256.empty() || inputSha256(bytes) != policy.sourceSha256) {
    fail("kernel-bound header policy has an unproved physical selected-header identity");
    return false;
  }
  const LocalKernelThreadBoundPolicyKey key{policy.sourcePath, policy.qualifierOffset};
  for (const auto &entry : kernelThreadBoundPolicies_) {
    const auto &other = entry.second;
    if (other.sourcePath == policy.sourcePath &&
        (other.qualifierOffset == policy.qualifierOffset ||
         other.declarationOffset == policy.declarationOffset) && !(other == policy)) {
      fail("kernel-bound header policy conflicts with a prior kernel identity/bound");
      return false;
    }
  }
  kernelThreadBoundPolicies_.emplace(key, policy);
  return true;
}

bool LocalHeaderClosurePlan::sealKernelThreadBoundPolicies(
    const std::string &sourcePath, const std::string &artifactPath,
    const std::string &stagedPath, const LocalKernelThreadBoundPolicies &applied) {
  LocalKernelThreadBoundPolicies expected;
  for (const auto &entry : kernelThreadBoundPolicies_)
    if (entry.second.sourcePath == sourcePath) expected.insert(entry);
  if (failed_ || expected != applied) {
    fail("kernel-bound header annotation was not independently applied exactly once");
    return false;
  }
  if (expected.empty()) return true;
  std::string source, artifact;
  if (!readFile(sourcePath, source) || !existsAndIsNonemptyRegular(stagedPath) ||
      !readFile(stagedPath, artifact) || inputSha256(artifact).empty()) {
    fail("kernel-bound staged header or its original input is missing");
    return false;
  }
  for (const auto &entry : expected) {
    const auto &policy = entry.second;
    if (canonicalExisting(sourcePath) != sourcePath || artifactPath != policy.artifactPath ||
        source.size() != policy.sourceBytes ||
        inputSha256(source) != policy.sourceSha256 ||
        artifact.find("ASCIFY_GLOBAL __launch_bounds__(" + std::to_string(policy.maximum) + ")") ==
            std::string::npos || kernelThreadBoundArtifacts_.count(entry.first)) {
      fail("kernel-bound staged header identity/annotation changed or was sealed twice");
      return false;
    }
  }
  const auto artifactHash = inputSha256(artifact);
  for (const auto &entry : expected) kernelThreadBoundArtifacts_[entry.first] = artifactHash;
  return true;
}

bool LocalHeaderClosurePlan::validateKernelThreadBoundPolicies(
    const std::string &stagedBundlePath) {
  if (failed_ || kernelThreadBoundArtifacts_.size() != kernelThreadBoundPolicies_.size()) {
    fail("kernel-bound header policy remains unfulfilled before publication");
    return false;
  }
  for (const auto &entry : kernelThreadBoundPolicies_) {
    const auto &policy = entry.second;
    const auto node = nodeBySource_.find(policy.sourcePath);
    std::string source, artifact;
    if (canonicalExisting(policy.sourcePath) != policy.sourcePath ||
        node == nodeBySource_.end() || nodes_[node->second].depth != 1 ||
        nodes_[node->second].artifactPath != policy.artifactPath ||
        !readFile(policy.sourcePath, source) || source.size() != policy.sourceBytes ||
        inputSha256(source) != policy.sourceSha256 ||
        !readFile(pathString(fs::path(stagedBundlePath) /
            nodes_[node->second].artifactRelativePath), artifact) ||
        inputSha256(artifact) != kernelThreadBoundArtifacts_.at(entry.first)) {
      fail("kernel-bound source or sealed artifact changed before publication");
      return false;
    }
  }
  return true;
}

bool LocalHeaderClosurePlan::validateStagedArtifacts(
    const std::string &rootStagedPath,
    const std::string &stagedBundlePath) {
  if (failed_ || !existsAndIsNonemptyRegular(rootStagedPath))
    return false;

  for (const LocalHeaderNode &node : nodes_) {
    if (node.state != LocalHeaderNodeState::Staged) {
      fail("local-header node was not staged: " + node.sourcePath);
      return false;
    }
    const fs::path staged = fs::path(stagedBundlePath) /
                            fs::path(node.artifactRelativePath);
    if (!existsAndIsNonemptyRegular(pathString(staged))) {
      fail("staged local-header artifact is missing: " + pathString(staged));
      return false;
    }
  }

  if (!validateKernelThreadBoundPolicies(stagedBundlePath)) return false;

  for (const LocalHeaderEdge &edge : edges_) {
    std::string parentStaged = rootStagedPath;
    if (edge.parentSourcePath != rootSourcePath_) {
      auto found = nodeBySource_.find(edge.parentSourcePath);
      if (found == nodeBySource_.end()) {
        fail("edge parent is absent from closure plan");
        return false;
      }
      parentStaged = pathString(fs::path(stagedBundlePath) /
                                nodes_[found->second].artifactRelativePath);
    }
    std::string content;
    if (!readFile(parentStaged, content) ||
        content.find(edge.emittedSpelling) == std::string::npos) {
      fail("staged artifact did not contain planned .dpp include: " +
           parentStaged);
      return false;
    }
  }
  return true;
}

bool ascifySourceWithLocalHeaderClosure(
    const std::string &mainSourceAbsPath,
    const std::string &rootOutputPath,
    const ct::CompilationDatabase *compDB,
    ct::CommonOptionsParser *OptionsParserPtr,
    const char *ascify_exe,
    bool recursive,
    bool inplace,
    bool analysisOnly) {
  if (mainSourceAbsPath.size() >= 4 &&
      mainSourceAbsPath.compare(mainSourceAbsPath.size() - 4, 4, ".dpp") ==
          0) {
    llvm::errs() << sAscify << sError
                 << "Refusing to retranslate a .dpp root with local-header "
                    "closure enabled: "
                 << mainSourceAbsPath << "\n";
    return false;
  }

  std::error_code absEc;
  fs::path finalRoot = rootOutputPath.empty()
                           ? fs::path(mainSourceAbsPath + ".dpp")
                           : fs::absolute(fs::path(rootOutputPath), absEc);
  if (absEc) {
    llvm::errs() << sAscify << sError
                 << "Cannot normalize root output path: " << rootOutputPath
                 << "\n";
    return false;
  }
  finalRoot = finalRoot.lexically_normal();
  std::error_code rootCanonicalEc;
  const fs::path sourceCanonical =
      fs::canonical(fs::path(mainSourceAbsPath), rootCanonicalEc);
  if (rootCanonicalEc) {
    llvm::errs() << sAscify << sError
                 << "Cannot canonicalize local-header root input: "
                 << mainSourceAbsPath << "\n";
    return false;
  }
  const fs::path outputCanonical =
      fs::weakly_canonical(finalRoot, rootCanonicalEc);
  if (rootCanonicalEc) {
    llvm::errs() << sAscify << sError
                 << "Cannot canonicalize local-header root output: "
                 << pathString(finalRoot) << "\n";
    return false;
  }
  if (!inplace && sourceCanonical == outputCanonical) {
    llvm::errs() << sAscify << sError
                 << "Root output aliases the input; use --inplace explicitly\n";
    return false;
  }
  const fs::path finalBundle =
      inplace ? fs::path(mainSourceAbsPath + ".ascify-headers")
              : fs::path(pathString(finalRoot) + ".headers");

  if (StandaloneDeviceExecutable) {
    std::string error;
    if (!recursive || inplace || analysisOnly || TargetPolicy!="dav-c310-vec" || TargetRecipe!="none" ||
        !ascify::PrepareStandaloneDeviceTarget(mainSourceAbsPath,pathString(finalRoot),pathString(finalBundle),ascify_exe,error)) {
      llvm::errs()<<sAscify<<sError<<"standalone target preparation: "<<error<<"\n";return false;
    }
  }
  LocalHeaderClosurePlan plan(
      mainSourceAbsPath, pathString(finalRoot), pathString(finalBundle),
      recursive ? LocalHeaderClosureMode::Recursive
                : LocalHeaderClosureMode::Direct);
  if (plan.failed()) {
    llvm::errs() << sAscify << sError << plan.failureReason() << "\n";
    return false;
  }

  SmallString<256> stagingPrefix(
      pathString(finalRoot.parent_path()));
  llvm::sys::path::append(stagingPrefix, ".ascify-local-closure");
  SmallString<256> stagingRoot;
  const std::error_code stageEc = llvm::sys::fs::createUniqueDirectory(
      stagingPrefix, stagingRoot);
  if (stageEc) {
    llvm::errs() << sAscify << sError << stageEc.message()
                 << ": creating local-header staging directory\n";
    return false;
  }
  const fs::path staging(stagingRoot.c_str());
  const fs::path stagedRoot = staging / "root.dpp";
  const fs::path stagedBundle = staging / "headers";

  std::string originalInput;
  if (recursive && !readFile(plan.rootSourcePath(), originalInput)) {
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }
  LocalHeaderInputEvidence discoveryEvidence;
  LocalHeaderRewriteContext rootContext;
  rootContext.plan = &plan;
  rootContext.sourcePath = plan.rootSourcePath();
  rootContext.artifactPath = plan.rootArtifactPath();
  rootContext.depth = 0;
  rootContext.inputEvidence = recursive ? &discoveryEvidence : nullptr;
  rootContext.allowInheritedHelperDiscovery = recursive;
  bool ok = ascifySingleSource(
      mainSourceAbsPath, pathString(stagedRoot), compDB, OptionsParserPtr,
      ascify_exe, mainSourceAbsPath, false, &rootContext);
  if (!ok || plan.failed()) {
    llvm::errs() << sAscify << sError
                 << "Local-header root staging failed: "
                 << (plan.failed() ? plan.failureReason() : mainSourceAbsPath)
                 << "\n";
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }

  if (rootContext.deferredInheritedHelperDiscovery &&
      (!recursive || plan.inheritedHelperHeaders().empty())) {
    llvm::errs() << sAscify << sError
                 << "Deferred helper discovery has no joint transaction\n";
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }

  // Selected leaves can depend on parent macros or declarations as well as a
  // recognized helper. Preserve the actual include position and prove equal
  // tokens/macro state; never reconstruct a guessed standalone environment.
  if (recursive && (!plan.inheritedHelperHeaders().empty() ||
                    !plan.inheritedSourceHeaders().empty())) {
    auto contextualize = [&]() -> bool {
      if (!plan.kernelThreadBoundPolicies().empty()) {
        plan.fail("kernel-bound selected-header policies cannot mix with contextual flattening");
        return false;
      }
      if (!discoveryEvidence.standardPreprocessing || AscifyAMAP) {
        plan.fail("contextual local headers require standard preprocessing "
                  "(--default-preprocessor) without --amap");
        return false;
      }
      if (TargetRecipe != "none") {
        plan.fail("contextual local headers do not admit target recipes");
        return false;
      }
      std::string currentInput;
      if (!readFile(plan.rootSourcePath(), currentInput) || currentInput != originalInput) {
        plan.fail("contextual root input changed during discovery");
        return false;
      }
      LocalHeaderClosurePlan originalPlan(mainSourceAbsPath, pathString(finalRoot),
                                         pathString(finalBundle), LocalHeaderClosureMode::Recursive);
      LocalHeaderInputEvidence originalEvidence;
      LocalHeaderRewriteContext originalContext;
      originalContext.plan = &originalPlan;
      originalContext.sourcePath = originalPlan.rootSourcePath();
      originalContext.artifactPath = originalPlan.rootArtifactPath();
      originalContext.virtualInput = &originalInput;
      originalContext.inputEvidence = &originalEvidence;
      originalContext.allowInheritedHelperDiscovery = true;
      if (!ascifySingleSource(mainSourceAbsPath, pathString(stagedRoot), compDB,
                              OptionsParserPtr, ascify_exe, mainSourceAbsPath, false,
                              &originalContext) || originalPlan.failed()) {
        plan.fail("original include-context proof parse failed");
        return false;
      }
      if (originalContext.deferredInheritedHelperDiscovery !=
          rootContext.deferredInheritedHelperDiscovery) {
        plan.fail("inherited helper discovery state changed during proof parse");
        return false;
      }
      // The parse used this saved buffer, not a fresh read in FileChanged.
      // Never label an old virtual buffer with a concurrently replaced root's SHA.
      const auto originalRootSha256 = inputSha256(originalInput);
      if (!originalEvidence.standardPreprocessing || originalRootSha256.empty() ||
          originalEvidence.fileSha256[originalPlan.rootSourcePath()] != originalRootSha256 ||
          originalEvidence.parsedRootSourcePath != originalPlan.rootSourcePath() ||
          discoveryEvidence.parsedRootSourcePath.empty() ||
          originalEvidence.parsedRootSha256 != originalRootSha256 ||
          discoveryEvidence.parsedRootSha256 != originalRootSha256 ||
          originalEvidence.fileEntries[originalEvidence.parsedRootSourcePath] != 1 ||
          discoveryEvidence.fileEntries[discoveryEvidence.parsedRootSourcePath] != 1 ||
          !originalEvidence.changedPathBinding.empty() ||
          !discoveryEvidence.changedPathBinding.empty()) {
        plan.fail("contextual root buffer identity or input path binding changed");
        return false;
      }
      if (originalPlan.inheritedHelperHeaders() != plan.inheritedHelperHeaders() ||
          originalPlan.inheritedSourceHeaders() != plan.inheritedSourceHeaders()) {
        plan.fail("inherited-context include graph changed during discovery");
        return false;
      }
      std::set<std::string> contextualHeaders = originalPlan.inheritedSourceHeaders();
      contextualHeaders.insert(originalPlan.inheritedHelperHeaders().begin(),
                               originalPlan.inheritedHelperHeaders().end());
      const bool requireHelperTransaction =
          !originalPlan.inheritedHelperHeaders().empty();
      struct InlineEdit { std::size_t begin, end; std::string text; };
      std::vector<InlineEdit> edits;
      std::vector<LocalHeaderContextInline> inlined;
      bool replayLiteralPragmas = false;
      const auto skippedInBothParses = [&](const LocalHeaderEdge &edge) {
        if (!edge.directLiteral || !edge.physicallySkipped || edge.isAngled ||
            edge.childSourcePath.empty() ||
            originalEvidence.fileEntries[edge.childSourcePath] != 1)
          return false;
        return std::any_of(discoveryEvidence.originalEdges.begin(),
                           discoveryEvidence.originalEdges.end(),
                           [&](const LocalHeaderEdge &prior) {
          return prior.directLiteral && prior.physicallySkipped && !prior.isAngled &&
              prior.parentSourcePath == edge.parentSourcePath &&
              prior.childSourcePath == edge.childSourcePath &&
              prior.originalSpelling == edge.originalSpelling &&
              prior.sourceOffset == edge.sourceOffset &&
              prior.filenameOffset == edge.filenameOffset;
        });
      };
      // Flattening a once-protected provider removes its physical once state.
      // A retained sibling may otherwise enter that provider a second time,
      // even if the sibling uses no parent declaration or helper macro. Close
      // over those already-selected root siblings before constructing edits.
      // This does not admit active nested includes or arbitrary include trees.
      const auto samePhysicalEdge = [&](const LocalHeaderEdge &a,
                                       const LocalHeaderEdge &b) {
        // The two main buffers have identical saved-source bytes above, but
        // discovery may use a physical temporary copy. Map only that root.
        return a.parentSourcePath == originalEvidence.parsedRootSourcePath &&
            b.parentSourcePath == discoveryEvidence.parsedRootSourcePath &&
            a.childSourcePath == b.childSourcePath &&
            a.originalSpelling == b.originalSpelling &&
            a.sourceOffset == b.sourceOffset &&
            a.filenameOffset == b.filenameOffset &&
            a.directLiteral == b.directLiteral &&
            a.isAngled == b.isAngled &&
            a.physicallySkipped == b.physicallySkipped;
      };
      const auto singleRootEntry = [&](const LocalHeaderInputEvidence &evidence,
                                        const std::string &path) {
        const LocalHeaderEdge *found = nullptr;
        for (const auto &edge : evidence.originalEdges) {
          if (edge.parentSourcePath != evidence.parsedRootSourcePath ||
              edge.childSourcePath != path) continue;
          if (found != nullptr) return static_cast<const LocalHeaderEdge *>(nullptr);
          found = &edge;
        }
        return found != nullptr && found->directLiteral && !found->isAngled &&
            !found->physicallySkipped ? found : nullptr;
      };
      if (requireHelperTransaction) {
        bool added = true;
        while (added) {
          added = false;
          for (const auto &edge : originalEvidence.originalEdges) {
            const auto &parent = edge.parentSourcePath;
            if (!contextualHeaders.count(edge.childSourcePath) ||
                contextualHeaders.count(parent) || parent == originalPlan.rootSourcePath())
              continue;
            const auto *originalRootEdge = singleRootEntry(originalEvidence, parent);
            const auto *discoveryRootEdge = singleRootEntry(discoveryEvidence, parent);
            if (!skippedInBothParses(edge) ||
                originalEvidence.fileEntries[parent] != 1 ||
                discoveryEvidence.fileEntries[parent] != 1 ||
                discoveryEvidence.fileEntries[edge.childSourcePath] != 1 ||
                !originalPlan.isSelectedRootHeader(parent) ||
                !plan.isSelectedRootHeader(parent) ||
                originalRootEdge == nullptr || discoveryRootEdge == nullptr ||
                !samePhysicalEdge(*originalRootEdge, *discoveryRootEdge)) {
              plan.fail("contextual skipped provider requires an identical selected root sibling: " + parent);
              return false;
            }
            contextualHeaders.insert(parent);
            added = true;
          }
        }
      }
      for (const auto &path : contextualHeaders) {
        const LocalHeaderEdge *selected = nullptr;
        unsigned rootEdgeCount = 0;
        bool extraEntry = false;
        for (const auto &edge : originalEvidence.originalEdges) {
          if (edge.childSourcePath != path) continue;
          if (edge.parentSourcePath == originalPlan.rootSourcePath())
            ++rootEdgeCount;
          else if (!skippedInBothParses(edge))
            extraEntry = true;
        }
        for (const auto &edge : originalPlan.edges())
          if (edge.childSourcePath == path) selected = &edge;
        if (rootEdgeCount != 1 || extraEntry || selected == nullptr ||
            selected->parentSourcePath != originalPlan.rootSourcePath() ||
            originalEvidence.fileEntries[path] != 1) {
          plan.fail("contextual local header requires one direct include occurrence: " + path);
          return false;
        }
        const bool hasPragmas = originalEvidence.pragmaFiles.count(path) != 0;
        if (hasPragmas) {
          if (!originalEvidence.literalContextPragmaFiles.count(path) ||
              !discoveryEvidence.literalContextPragmaFiles.count(path) ||
              !originalEvidence.ordinaryPhysicalInput || !discoveryEvidence.ordinaryPhysicalInput ||
              originalEvidence.hasPhysicalLineDirective || discoveryEvidence.hasPhysicalLineDirective ||
              originalEvidence.pragmaSha256.empty() ||
              originalEvidence.pragmaSha256 != discoveryEvidence.pragmaSha256 ||
              originalEvidence.contextOnceLineOffsets[path] !=
                  discoveryEvidence.contextOnceLineOffsets[path]) {
            plan.fail("contextual local header requires a leaf without pragmas; "
                      "literal pragma replay is not proved: " + path);
            return false;
          }
          replayLiteralPragmas = true;
        }
        std::string contents;
        if (!readFile(path, contents) || originalEvidence.fileSha256[path].empty() ||
            inputSha256(contents) != originalEvidence.fileSha256[path] ||
            originalEvidence.fileSha256[path] != discoveryEvidence.fileSha256[path]) {
          plan.fail("contextual local header changed or has no source identity: " + path);
          return false;
        }
        if (hasPragmas) {
          // Exactly one original file entry and every skipped re-entry were
          // proven above. A moved once pragma would name the root file; blank
          // only its physical line in the virtual copy. Joint token/macro and
          // full non-once pragma event equality still have to pass below.
          for (const auto offset : originalEvidence.contextOnceLineOffsets[path]) {
            if (offset >= contents.size() || (offset && contents[offset - 1] != '\n')) {
              plan.fail("contextual once has no physical line anchor: " + path);
              return false;
            }
            const auto newline = contents.find('\n', offset);
            if (newline == std::string::npos) {
              plan.fail("contextual once requires a terminated physical line: " + path);
              return false;
            }
            const auto line = contents.substr(offset, newline + 1 - offset);
            static const std::regex onceLine(
                R"re(^[ \t]*#[ \t]*pragma[ \t]+once[ \t]*(//[^\r\n]*)?\r?\n$)re");
            if (!std::regex_match(line, onceLine)) {
              plan.fail("contextual once line changed after source proof: " + path);
              return false;
            }
            for (auto index = offset; index < newline; ++index)
              if (contents[index] != '\r') contents[index] = ' ';
          }
        }
        unsigned quotedEdges = 0;
        for (const auto &edge : originalEvidence.originalEdges) {
          if (edge.parentSourcePath != path || edge.isAngled) continue;
          ++quotedEdges;
          if (!requireHelperTransaction || !skippedInBothParses(edge) ||
              edge.sourceOffset >= contents.size()) {
            plan.fail("contextual local header requires a leaf without pragmas; "
                      "nested include was not physically skipped: " + path);
            return false;
          }
          const auto previous = contents.rfind('\n', edge.sourceOffset);
          const auto begin = previous == std::string::npos ? 0 : previous + 1;
          const auto newline = contents.find('\n', edge.sourceOffset);
          const auto end = newline == std::string::npos ? contents.size() : newline + 1;
          const auto line = contents.substr(begin, end - begin);
          std::smatch match;
          static const std::regex skippedLine(
              R"re(^[ \t]*#[ \t]*include[ \t]+"([^"\r\n]+)"[ \t]*(//[^\r\n]*)?\r?\n?$)re");
          if (!std::regex_match(line, match, skippedLine) ||
              match[1].str() != edge.originalSpelling ||
              line.find('\\') != std::string::npos ||
              line.find("?" "?/") != std::string::npos ||
              (begin > 1 && contents[begin - 2] == '\\')) {
            plan.fail("contextual skipped include requires one literal directive line: " + path);
            return false;
          }
          // This include contributed no tokens in either original parse.
          // Remove only that directive in the virtual input, retaining line
          // boundaries. Never replay its relative lookup from the root.
          for (auto index = begin; index != end; ++index)
            if (contents[index] != '\n' && contents[index] != '\r')
              contents[index] = ' ';
        }
        if (originalEvidence.quotedIncludeParents.count(path) && quotedEdges == 0) {
          plan.fail("contextual nested include has no bound edge: " + path);
          return false;
        }
        const auto offset = selected->sourceOffset;
        if (offset >= originalInput.size() || selected->resumeLine == 0 ||
            selected->resumeFile.find_first_of("\r\n") != std::string::npos ||
            path.find_first_of("\r\n\t") != std::string::npos ||
            contents.empty() || contents.back() != '\n') {
          plan.fail("contextual include has no reproducible source-line boundary: " + path);
          return false;
        }
        const auto previous = originalInput.rfind('\n', offset);
        const auto begin = previous == std::string::npos ? 0 : previous + 1;
        const auto newline = originalInput.find('\n', offset);
        const auto end = newline == std::string::npos ? originalInput.size() : newline + 1;
        const std::string line = originalInput.substr(begin, end - begin);
        std::smatch includeMatch;
        static const std::regex literalLine(
            R"re(^[ \t]*#[ \t]*include[ \t]+"([^"\r\n]+)"[ \t]*(//[^\r\n]*)?\r?\n?$)re");
        if (!std::regex_match(line, includeMatch, literalLine) ||
            includeMatch[1].str() != selected->originalSpelling ||
            (begin > 1 && originalInput[begin - 2] == '\\')) {
          plan.fail("contextual include must be a single literal directive line: " + path);
          return false;
        }
        std::string replacement = "#line 1 \"" + lineFilename(path) + "\"\n" + contents;
        replacement += "#line " + std::to_string(selected->resumeLine) + " \"" +
                       lineFilename(selected->resumeFile) + "\"\n";
        edits.push_back({begin, end, std::move(replacement)});
        inlined.push_back({path, originalEvidence.fileSha256[path], offset});
      }
      if (edits.empty()) {
        plan.fail("contextual local header has no proven inline candidate");
        return false;
      }
      std::sort(edits.begin(), edits.end(), [](const InlineEdit &a, const InlineEdit &b) {
        return a.begin > b.begin;
      });
      std::string flattened = originalInput;
      for (const auto &edit : edits) flattened.replace(edit.begin, edit.end - edit.begin, edit.text);
      LocalHeaderClosurePlan jointPlan(mainSourceAbsPath, pathString(finalRoot),
                                      pathString(finalBundle), LocalHeaderClosureMode::Recursive);
      LocalHeaderInputEvidence jointEvidence;
      LocalHeaderRewriteContext jointContext;
      jointContext.plan = &jointPlan;
      jointContext.sourcePath = jointPlan.rootSourcePath();
      jointContext.artifactPath = jointPlan.rootArtifactPath();
      jointContext.virtualInput = &flattened;
      jointContext.inlinedContextualHeaders = &inlined;
      jointContext.inputEvidence = &jointEvidence;
      jointContext.requireHelperTransaction = requireHelperTransaction;
      jointContext.sourceOnlyJointInput = !requireHelperTransaction &&
          !originalPlan.inheritedSourceHeaders().empty();
      if (!ascifySingleSource(mainSourceAbsPath, pathString(stagedRoot), compDB,
                              OptionsParserPtr, ascify_exe, mainSourceAbsPath, false,
                              &jointContext) || jointPlan.failed() ||
          (requireHelperTransaction && !jointContext.helperTransactionCommitted)) {
        plan.fail(requireHelperTransaction
                      ? "contextual joint helper transaction could not be proven"
                      : "contextual joint source parse could not be proven");
        return false;
      }
      if (!jointEvidence.standardPreprocessing ||
          originalEvidence.tokenSha256.empty() || originalEvidence.macroSha256.empty() ||
          originalEvidence.tokenSha256 != jointEvidence.tokenSha256 ||
          originalEvidence.macroSha256 != jointEvidence.macroSha256) {
        plan.fail("contextual local-header expanded tokens or final macro state differ");
        return false;
      }
      if (originalEvidence.providerIdentities != jointEvidence.providerIdentities ||
          originalEvidence.providerSizes != jointEvidence.providerSizes ||
          originalEvidence.dynamicWarpSdkTuple != jointEvidence.dynamicWarpSdkTuple) {
        plan.fail("contextual original SDK provider identities changed during joint parse");
        return false;
      }
      if (replayLiteralPragmas &&
          (!jointEvidence.ordinaryPhysicalInput || jointEvidence.pragmaSha256.empty() ||
           originalEvidence.pragmaSha256 != jointEvidence.pragmaSha256)) {
        plan.fail("contextual literal pragma payload, order or position differs");
        return false;
      }
      if (!jointEvidence.changedPathBinding.empty()) {
        plan.fail("contextual input path binding changed during joint parse: " +
                  jointEvidence.changedPathBinding);
        return false;
      }
      for (const auto &binding : jointEvidence.pathBindings) {
        const auto previous = originalEvidence.pathBindings.find(binding.first);
        if (previous == originalEvidence.pathBindings.end() || previous->second != binding.second) {
          plan.fail("contextual expansion changed an input path binding: " + binding.first);
          return false;
        }
      }
      for (const auto &file : jointEvidence.fileSha256) {
        if (!originalEvidence.fileSha256.count(file.first) ||
            originalEvidence.fileSha256.at(file.first) != file.second) {
          plan.fail("contextual expansion changed a dependency input: " + file.first);
          return false;
        }
      }
      jointPlan.retainContextEvidence(originalEvidence, inlined);
      if (!jointPlan.verifyContextInputs()) {
        plan.fail(jointPlan.failureReason());
        return false;
      }
      plan = std::move(jointPlan);
      llvm::outs() << sAscify << "Proven contextual local-header expansion: "
                   << inlined.size() << " leaf header(s), "
                   << (requireHelperTransaction ? "joint helper transaction"
                                                : "original parent source context")
                   << "\n";
      return true;
    };
    if (!contextualize()) {
      llvm::errs() << sAscify << sError << plan.failureReason() << "\n";
      llvm::sys::fs::remove_directories(stagingRoot);
      return false;
    }
  }

  std::size_t index = 0;
  while (plan.nextDiscovered(index)) {
    plan.markTranslating(index);
    const LocalHeaderNode node = plan.node(index);
    const fs::path stagedHeader =
        stagedBundle / fs::path(node.artifactRelativePath);
    const std::error_code mkdirEc = llvm::sys::fs::create_directories(
        pathString(stagedHeader.parent_path()));
    if (mkdirEc) {
      plan.markFailed(index, "cannot create staged header directory");
      break;
    }

    LocalHeaderRewriteContext headerContext;
    headerContext.plan = &plan;
    headerContext.sourcePath = node.sourcePath;
    headerContext.artifactPath = node.artifactPath;
    headerContext.depth = node.depth;
    ok = ascifySingleSource(node.sourcePath, pathString(stagedHeader), compDB,
                            OptionsParserPtr, ascify_exe, node.sourcePath,
                            false, &headerContext);
    if (!ok || plan.failed()) {
      plan.markFailed(index, "local-header translation failed: " +
                                 node.sourcePath +
                                 " (standalone header parse; parent "
                                 "macro/declaration context is not replayed)");
      break;
    }
    if (headerContext.leadingPragmaOnce) {
      // Separate root bundles are distinct files to the target preprocessor.
      // Preserve the once identity of the canonical original across bundles.
      std::string translated;
      const std::string digest = inputSha256(node.sourcePath);
      if (digest.empty() || !readFile(pathString(stagedHeader), translated)) {
        plan.markFailed(index, "cannot identify translated pragma-once header");
        break;
      }
      const std::string guard = "ASCIFY_LOCAL_HEADER_ONCE_" + digest;
      std::ofstream out(stagedHeader, std::ios::binary | std::ios::trunc);
      out << "#ifndef " << guard << "\n#define " << guard << "\n"
          << translated << "\n#endif\n";
      out.close();
      if (!out) {
        plan.markFailed(index, "cannot stage translated pragma-once header");
        break;
      }
    }
    if (!plan.sealKernelThreadBoundPolicies(node.sourcePath, node.artifactPath,
            pathString(stagedHeader), headerContext.appliedKernelThreadBoundPolicies)) {
      plan.markFailed(index, "kernel-bound selected-header annotation was not sealed");
      break;
    }
    plan.markStaged(index);
  }

  if (StandaloneDeviceExecutable) {
    std::string error;
    if (!plan.allDeviceInlineApplied() || plan.deviceInlineProjectStamp().empty() ||
        !ascify::ValidateDeviceInlineProjectSnapshot(plan.rootSourcePath(),
            plan.deviceInlineProjectStamp(),error)) {
      llvm::errs()<<sAscify<<sError<<"device inline project transaction incomplete/changed: "<<error<<"\n";
      llvm::sys::fs::remove_directories(stagingRoot);return false;
    }
  }
  if (!plan.verifyContextInputs() || !plan.validateArtifactIsolation(inplace)) {
    llvm::errs() << sAscify << sError
                 << "Local-header artifact isolation failed: "
                 << plan.failureReason() << "\n";
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }

  if (!plan.validateStagedArtifacts(pathString(stagedRoot),
                                    pathString(stagedBundle))) {
    llvm::errs() << sAscify << sError
                 << "Local-header closure validation failed: "
                 << plan.failureReason() << "\n";
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }

  if (StandaloneDeviceExecutable) {
    std::string error;
    std::vector<std::pair<std::string,std::string>> translatedHeaders;
    for (const auto& node : plan.nodes()) translatedHeaders.emplace_back(node.sourcePath,node.artifactRelativePath);
    if (!plan.hasPublishedBundle() || !ascify::BuildStandaloneDeviceTarget(pathString(stagedRoot),pathString(stagedBundle),translatedHeaders,error)) {
      llvm::errs()<<sAscify<<sError<<"standalone target build: "<<error<<"\n";
      // Failed compiler evidence remains in this private staging directory.
      return false;
    }
  }
  if (analysisOnly) {
    llvm::sys::fs::remove_directories(stagingRoot);
    return true;
  }

  std::vector<std::pair<std::string,std::string>> deviceArtifacts;
  if (StandaloneDeviceExecutable) {
    std::string error;
    if (!ascify::GetStandaloneDeviceArtifacts(pathString(stagedBundle),deviceArtifacts,error)) {
      llvm::errs()<<sAscify<<sError<<"standalone artifact sealing: "<<error<<"\n";return false;
    }
  }
  if (plan.hasPublishedBundle()) {
    const std::error_code bundleEc = llvm::sys::fs::create_directories(
        pathString(stagedBundle));
    if (bundleEc ||
        !writeManifest(pathString(stagedBundle /
                                  ".ascify-local-closure"), plan, deviceArtifacts)) {
      llvm::errs() << sAscify << sError
                   << "Cannot write local-header closure manifest\n";
      llvm::sys::fs::remove_directories(stagingRoot);
      return false;
    }
  }

  if (StandaloneDeviceExecutable) {
    std::string error;std::vector<std::pair<std::string,std::string>> checkedArtifacts;
    if (!plan.verifyContextInputs() || !ascify::GetStandaloneDeviceArtifacts(pathString(stagedBundle),checkedArtifacts,error)) {
      llvm::errs()<<sAscify<<sError<<"standalone publication snapshot changed: "<<error<<"\n";return false;
    }
  }
  if (!publishClosure(pathString(stagedRoot), pathString(stagedBundle),
                      pathString(finalRoot), pathString(finalBundle),
                      plan.hasPublishedBundle())) {
    llvm::sys::fs::remove_directories(stagingRoot);
    return false;
  }

  llvm::sys::fs::remove_directories(stagingRoot);
  llvm::outs() << sAscify << "Published translated local include closure: "
               << plan.nodes().size() << " unique header(s), "
               << plan.stats().selectedIncludeEdges << " redirected edge(s)\n";
  return true;
}
