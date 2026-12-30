#include "backend/mps/MetalShaderLibrary.h"

#include "Exception.h"
#include "backend/mps/MPSDevice.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#ifdef TP_MPS_EMBED_METALLIB
// Optional fallback generated from the compiled .metallib by
// tools/write_metallib_headers.py when TP_MPS_EMBED_METALLIB=ON.
#include "mps/Quantized_metallib.h"
#ifdef TP_MPS_EMBED_METALLIB_M4
#include "mps/Metal4_metallib.h"
#endif
#endif

namespace tensorplay {
namespace mps {

namespace {

uint64_t fnv1a64(const void* data, size_t len) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint64_t>(bytes[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string hex64(uint64_t v) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << v;
  return oss.str();
}

std::string computeFileFingerprint(const std::string& path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) {
    return "file:unstat:" + path;
  }
  std::ostringstream oss;
  oss << "file:sz=" << static_cast<uint64_t>(st.st_size)
      << ":mt=" << static_cast<int64_t>(st.st_mtimespec.tv_sec)
      << "." << static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  return oss.str();
}

std::string computeDataFingerprint(const unsigned char* data,
                                   unsigned long size) {
  const uint64_t hash = fnv1a64(data, static_cast<size_t>(size));
  std::ostringstream oss;
  oss << "mem:sz=" << size << ":h=" << hex64(hash);
  return oss.str();
}

bool isDisabledEnvValue(const char* raw) {
  if (raw == nullptr) {
    return false;
  }
  std::string s(raw);
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s == "0" || s == "off" || s == "false" || s == "no" || s == "none";
}

std::string resolvePipelineCachePath(const std::string& override_path,
                                     bool* disabled_out) {
  *disabled_out = false;
  std::string configured = override_path;
  if (configured.empty()) {
    const char* env_val = std::getenv("TP_MPS_PIPELINE_CACHE");
    if (isDisabledEnvValue(env_val)) {
      *disabled_out = true;
      return "";
    }
    if (env_val != nullptr && env_val[0] != '\0') {
      configured = env_val;
    }
  }

  if (configured.empty()) {
    const char* home = std::getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
      return std::string(home) + "/.cache/tensorplay/metal_pipelines.metallib";
    }
    return "/tmp/tensorplay_metal_pipelines.metallib";
  }

  if (configured.back() == '/') {
    return configured + "metal_pipelines.metallib";
  }
  struct stat st {};
  if (stat(configured.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
    return configured + "/metal_pipelines.metallib";
  }
  return configured;
}

bool ensureParentDirectory(const std::string& file_path) {
  try {
    const std::filesystem::path p(file_path);
    const std::filesystem::path parent = p.parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent);
    }
    return true;
  } catch (...) {
    return false;
  }
}

bool readStampFile(const std::string& stamp_path,
                   std::string* prefix_out,
                   size_t* count_out) {
  std::ifstream ifs(stamp_path);
  if (!ifs.is_open()) {
    return false;
  }
  std::string line;
  if (!std::getline(ifs, line)) {
    return false;
  }
  const auto sep = line.rfind("|count=");
  if (sep == std::string::npos) {
    return false;
  }
  *prefix_out = line.substr(0, sep);
  try {
    *count_out = static_cast<size_t>(std::stoull(line.substr(sep + 7)));
  } catch (...) {
    *count_out = 0;
  }
  return true;
}

void writeStampFileAtomic(const std::string& stamp_path,
                          const std::string& prefix,
                          size_t count) {
  const std::string tmp =
      stamp_path + ".tmp." + std::to_string(static_cast<long>(getpid()));
  {
    std::ofstream ofs(tmp, std::ios::trunc);
    if (!ofs.is_open()) {
      return;
    }
    ofs << prefix << "|count=" << count << "\n";
    ofs.flush();
    if (!ofs.good()) {
      std::remove(tmp.c_str());
      return;
    }
  }
  if (std::rename(tmp.c_str(), stamp_path.c_str()) != 0) {
    std::remove(tmp.c_str());
  }
}

std::string resolveSidecarDir() {
  Dl_info info{};
  if (dladdr(
          reinterpret_cast<const void*>(&MetalShaderLibrary::getBundledLibrary),
          &info) != 0 &&
      info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
    std::string lib_path(info.dli_fname);
    const auto slash = lib_path.find_last_of('/');
    if (slash != std::string::npos) {
      return lib_path.substr(0, slash + 1);
    }
  }
  return "";
}

bool getReadableFileMtimeNs(const std::string& path, int64_t* mtime_ns_out) {
  if (access(path.c_str(), R_OK) != 0) {
    return false;
  }
  struct stat st {};
  if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return false;
  }
  *mtime_ns_out = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                  static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  return true;
}

bool isManifestPath(const std::string& path) {
  constexpr const char kSuffix[] = "/manifest.txt";
  const size_t suffix_len = sizeof(kSuffix) - 1;
  return path == "manifest.txt" ||
         (path.size() >= suffix_len &&
          path.compare(path.size() - suffix_len, suffix_len, kSuffix) == 0);
}

std::string deriveMetal4OverlayPath(const std::string& base_path) {
  constexpr const char kExt[] = ".metallib";
  constexpr const char kM4Suffix[] = "_m4.metallib";
  const size_t ext_len = sizeof(kExt) - 1;
  const size_t m4_len = sizeof(kM4Suffix) - 1;
  if (base_path.size() < ext_len ||
      base_path.compare(base_path.size() - ext_len, ext_len, kExt) != 0) {
    return "";
  }
  if (base_path.size() >= m4_len &&
      base_path.compare(base_path.size() - m4_len, m4_len, kM4Suffix) == 0) {
    return "";
  }
  return base_path.substr(0, base_path.size() - ext_len) + kM4Suffix;
}

MTLLanguageVersion resolveMetalLanguageVersion(const std::string& std_str) {
  if (std_str == "4.0" || std_str == "4.1" || std_str == "metal4.0" ||
      std_str == "metal4.1") {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (MetalShaderLibrary::supportsMetal4()) {
        return MTLLanguageVersion4_0;
      }
    }
#endif
  }
  if (std_str == "3.2" || std_str == "metal3.2" || std_str == "4.0" ||
      std_str == "4.1" || std_str == "metal4.0" || std_str == "metal4.1") {
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
      return MTLLanguageVersion3_2;
    }
#endif
  }
  return MTLLanguageVersion3_1;
}

MetalShaderLibrary* createBundledLibrary() {
  MetalShaderLibrary* lib = nullptr;
  if (const char* env_path = std::getenv("TP_MPS_METALLIB_PATH");
      env_path != nullptr && env_path[0] != '\0') {
    lib = new MetalShaderLibrary(std::string(env_path));
  } else {
    const std::string sidecar_dir = resolveSidecarDir();
    const std::string sidecar_metallib = sidecar_dir + "mps_shaders.metallib";
    const std::string sidecar_bundle_dir = sidecar_dir + "mps_shaders_src";
    const std::string sidecar_manifest = sidecar_bundle_dir + "/manifest.txt";

    int64_t metallib_mt = -1;
    int64_t manifest_mt = -1;
    const bool has_metallib =
        getReadableFileMtimeNs(sidecar_metallib, &metallib_mt);
    const bool has_manifest =
        getReadableFileMtimeNs(sidecar_manifest, &manifest_mt);

    if (has_metallib && (!has_manifest || metallib_mt >= manifest_mt)) {
      lib = new MetalShaderLibrary(sidecar_metallib);
    } else if (has_manifest) {
      lib = new MetalShaderLibrary(sidecar_bundle_dir);
    } else {
#ifdef TP_MPS_EMBED_METALLIB
      lib = new MetalShaderLibrary(kQuantizedMetallib, kQuantizedMetallibSize);
      if (MetalShaderLibrary::supportsMetal4()) {
        const std::string sidecar_m4 =
            sidecar_dir + "mps_shaders_m4.metallib";
        if (!lib->loadMetal4Overlay(sidecar_m4)) {
#ifdef TP_MPS_EMBED_METALLIB_M4
          lib->loadMetal4OverlayData(kMetal4Metallib, kMetal4MetallibSize);
#endif
        }
      }
#else
      TP_THROW(
          RuntimeError,
          "Metal shader library not found at ",
          sidecar_metallib,
          " or ",
          sidecar_manifest,
          " (set TP_MPS_METALLIB_PATH or rebuild the mps_shaders target)");
#endif
    }
  }
  lib->enablePipelineCache();
  return lib;
}

} // namespace

// ---------------------------------------------------------------------------
// FunctionConstantSpec
// ---------------------------------------------------------------------------

FunctionConstantSpec& FunctionConstantSpec::setEntry(uint32_t index,
                                                     Kind kind,
                                                     uint64_t bits) {
  for (auto& e : entries_) {
    if (e.index == index) {
      e.kind = kind;
      e.bits = bits;
      return *this;
    }
  }
  entries_.push_back(Entry{index, kind, bits});
  return *this;
}

FunctionConstantSpec& FunctionConstantSpec::setBool(uint32_t index,
                                                    bool value) {
  return setEntry(index, Kind::Bool, value ? 1ULL : 0ULL);
}

FunctionConstantSpec& FunctionConstantSpec::setInt32(uint32_t index,
                                                     int32_t value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return setEntry(index, Kind::Int32, static_cast<uint64_t>(bits));
}

FunctionConstantSpec& FunctionConstantSpec::setUInt32(uint32_t index,
                                                      uint32_t value) {
  return setEntry(index, Kind::UInt32, static_cast<uint64_t>(value));
}

FunctionConstantSpec& FunctionConstantSpec::setInt64(uint32_t index,
                                                     int64_t value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return setEntry(index, Kind::Int64, bits);
}

FunctionConstantSpec& FunctionConstantSpec::setUInt64(uint32_t index,
                                                      uint64_t value) {
  return setEntry(index, Kind::UInt64, value);
}

FunctionConstantSpec& FunctionConstantSpec::setFloat(uint32_t index,
                                                     float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return setEntry(index, Kind::Float, static_cast<uint64_t>(bits));
}

std::string FunctionConstantSpec::cacheKey(const std::string& fname) const {
  if (entries_.empty()) {
    return fname;
  }
  std::vector<Entry> sorted = entries_;
  std::sort(sorted.begin(), sorted.end(), [](const Entry& a, const Entry& b) {
    return a.index < b.index;
  });
  std::ostringstream oss;
  oss << fname << "#fc:";
  for (const Entry& e : sorted) {
    oss << e.index << ":" << static_cast<unsigned>(e.kind) << "="
        << std::hex << e.bits << std::dec << ";";
  }
  return oss.str();
}

MTLFunctionConstantValues* FunctionConstantSpec::build() const {
  MTLFunctionConstantValues* values = [[MTLFunctionConstantValues alloc] init];
  for (const Entry& e : entries_) {
    switch (e.kind) {
      case Kind::Bool: {
        bool v = (e.bits != 0);
        [values setConstantValue:&v type:MTLDataTypeBool atIndex:e.index];
        break;
      }
      case Kind::Int32: {
        uint32_t raw = static_cast<uint32_t>(e.bits);
        int32_t v = 0;
        std::memcpy(&v, &raw, sizeof(v));
        [values setConstantValue:&v type:MTLDataTypeInt atIndex:e.index];
        break;
      }
      case Kind::UInt32: {
        uint32_t v = static_cast<uint32_t>(e.bits);
        [values setConstantValue:&v type:MTLDataTypeUInt atIndex:e.index];
        break;
      }
      case Kind::Int64: {
        int64_t v = 0;
        std::memcpy(&v, &e.bits, sizeof(v));
        [values setConstantValue:&v type:MTLDataTypeLong atIndex:e.index];
        break;
      }
      case Kind::UInt64: {
        uint64_t v = e.bits;
        [values setConstantValue:&v type:MTLDataTypeULong atIndex:e.index];
        break;
      }
      case Kind::Float: {
        uint32_t raw = static_cast<uint32_t>(e.bits);
        float v = 0.0f;
        std::memcpy(&v, &raw, sizeof(v));
        [values setConstantValue:&v type:MTLDataTypeFloat atIndex:e.index];
        break;
      }
    }
  }
  return values;
}

// ---------------------------------------------------------------------------
// MetalShaderLibrary
// ---------------------------------------------------------------------------

bool MetalShaderLibrary::supportsMetal4() {
  if (isDisabledEnvValue(std::getenv("TP_MPS_METAL4_LIB"))) {
    return false;
  }
  return is_macos_at_least(MacOSVersion::MACOS_26_0) && has_metal4();
}

bool MetalShaderLibrary::hasMetal4Library() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return m4_library_ != nil;
}

MetalShaderLibrary::MetalShaderLibrary(const std::string& path) {
  struct stat st {};
  if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
    const std::string manifest =
        path.back() == '/' ? (path + "manifest.txt") : (path + "/manifest.txt");
    loadFromSourceBundle(manifest);
    return;
  }
  if (isManifestPath(path)) {
    loadFromSourceBundle(path);
    return;
  }

  source_fingerprint_ = computeFileFingerprint(path);
  @autoreleasepool {
    NSError* error = nil;
    id<MTLDevice> dev = MPSDevice::getInstance()->device();
    if (!dev) {
      TP_THROW(RuntimeError,
               "Failed to load Metal shader library from ",
               path,
               ": MPS device is not available (no Apple Silicon Metal GPU)");
    }
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    MTLLibrary_t lib = [dev newLibraryWithURL:url error:&error];
    if (!lib) {
      TP_THROW(RuntimeError,
               "Failed to load Metal shader library from ",
               path,
               ": ",
               error ? [[error localizedDescription] UTF8String]
                     : "unknown error");
    }
    base_library_ = lib;
    indexBundledLibrary(base_library_, /*overwrite=*/false);
  }
  if (supportsMetal4()) {
    const std::string m4_path = deriveMetal4OverlayPath(path);
    if (!m4_path.empty()) {
      loadMetal4Overlay(m4_path);
    }
  }
}

MetalShaderLibrary::MetalShaderLibrary(const unsigned char* data,
                                       unsigned long size)
    : source_fingerprint_(computeDataFingerprint(data, size)) {
  @autoreleasepool {
    NSError* error = nil;
    id<MTLDevice> dev = MPSDevice::getInstance()->device();
    if (!dev) {
      TP_THROW(RuntimeError,
               "Failed to load embedded metallib: "
               "MPS device is not available (no Apple Silicon Metal GPU)");
    }
    dispatch_data_t dd = dispatch_data_create(
        data, size, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    MTLLibrary_t lib = [dev newLibraryWithData:dd error:&error];
    dispatch_release(dd);
    if (!lib) {
      TP_THROW(RuntimeError,
               "Failed to load embedded metallib: ",
               error ? [[error localizedDescription] UTF8String]
                     : "unknown error");
    }
    base_library_ = lib;
    indexBundledLibrary(base_library_, /*overwrite=*/false);
  }
}

void MetalShaderLibrary::attachMetal4OverlayLocked(
    MTLLibrary_t lib,
    const std::string& m4_fingerprint) {
  if (m4_library_ != nil) {
    [m4_library_ release];
    m4_library_ = nil;
    func_to_bundled_lib_.clear();
    if (base_library_ != nil) {
      indexBundledLibrary(base_library_, /*overwrite=*/false);
    }
    for (MTLLibrary_t unit : bundled_libraries_) {
      indexBundledLibrary(unit, /*overwrite=*/false);
    }
  }
  m4_library_ = lib;
  indexBundledLibrary(m4_library_, /*overwrite=*/true);
  source_fingerprint_ += "|m4=" + m4_fingerprint;
}

bool MetalShaderLibrary::loadMetal4Overlay(const std::string& m4_path) {
  if (!supportsMetal4() || m4_path.empty() ||
      access(m4_path.c_str(), R_OK) != 0) {
    return false;
  }
  struct stat st {};
  if (stat(m4_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return false;
  }
  @autoreleasepool {
    id<MTLDevice> device = MPSDevice::getInstance()->device();
    if (!device) {
      return false;
    }
    NSError* error = nil;
    NSString* ns_path = [NSString stringWithUTF8String:m4_path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    MTLLibrary_t lib = [device newLibraryWithURL:url error:&error];
    if (!lib) {
      std::fprintf(
          stderr,
          "[TensorPlay MPS] Warning: failed to load Metal 4 shader overlay %s "
          "(falling back to Metal 3.2 base library): %s\n",
          m4_path.c_str(),
          error ? [[error localizedDescription] UTF8String] : "unknown error");
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    attachMetal4OverlayLocked(lib, computeFileFingerprint(m4_path));
    return true;
  }
}

bool MetalShaderLibrary::loadMetal4OverlayData(const unsigned char* data,
                                               unsigned long size) {
  if (!supportsMetal4() || data == nullptr || size == 0) {
    return false;
  }
  @autoreleasepool {
    id<MTLDevice> device = MPSDevice::getInstance()->device();
    if (!device) {
      return false;
    }
    NSError* error = nil;
    dispatch_data_t dd = dispatch_data_create(
        data, size, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    MTLLibrary_t lib = [device newLibraryWithData:dd error:&error];
    dispatch_release(dd);
    if (!lib) {
      std::fprintf(
          stderr,
          "[TensorPlay MPS] Warning: failed to load embedded Metal 4 shader "
          "overlay (falling back to Metal 3.2 base library): %s\n",
          error ? [[error localizedDescription] UTF8String] : "unknown error");
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    attachMetal4OverlayLocked(lib, computeDataFingerprint(data, size));
    return true;
  }
}

void MetalShaderLibrary::indexBundledLibrary(MTLLibrary_t lib, bool overwrite) {
  if (!lib) {
    return;
  }
  @autoreleasepool {
    NSArray<NSString*>* names = [lib functionNames];
    if (!names) {
      return;
    }
    for (NSString* name in names) {
      const char* utf8 = [name UTF8String];
      if (utf8 != nullptr && utf8[0] != '\0') {
        if (overwrite) {
          func_to_bundled_lib_[std::string(utf8)] = lib;
        } else {
          func_to_bundled_lib_.emplace(std::string(utf8), lib);
        }
      }
    }
  }
}

void MetalShaderLibrary::loadFromSourceBundle(
    const std::string& manifest_path) {
  std::ifstream mfs(manifest_path, std::ios::binary);
  if (!mfs.is_open()) {
    TP_THROW(RuntimeError,
             "Failed to open Metal shader bundle manifest: ",
             manifest_path);
  }
  std::ostringstream moss;
  moss << mfs.rdbuf();
  const std::string manifest_text = moss.str();
  const uint64_t manifest_hash =
      fnv1a64(manifest_text.data(), manifest_text.size());
  {
    std::ostringstream fp;
    fp << "bundle:sz=" << manifest_text.size() << ":h=" << hex64(manifest_hash)
       << ":m4=" << (supportsMetal4() ? 1 : 0);
    source_fingerprint_ = fp.str();
  }

  struct ShaderUnit {
    std::string filename;
    std::string std_ver;
    std::string source;
  };
  std::vector<ShaderUnit> units;
  const std::filesystem::path bundle_dir =
      std::filesystem::path(manifest_path).parent_path();

  std::istringstream iss(manifest_text);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const size_t p1 = line.find('|');
    if (p1 == std::string::npos) {
      continue;
    }
    const size_t p2 = line.find('|', p1 + 1);
    ShaderUnit u;
    u.filename = line.substr(0, p1);
    u.std_ver = (p2 == std::string::npos) ? line.substr(p1 + 1)
                                          : line.substr(p1 + 1, p2 - p1 - 1);
    const std::filesystem::path shader_path = bundle_dir / u.filename;
    std::ifstream sfs(shader_path, std::ios::binary);
    if (!sfs.is_open()) {
      TP_THROW(RuntimeError,
               "Failed to read Metal shader source ",
               shader_path.string(),
               " referenced by ",
               manifest_path);
    }
    std::ostringstream soss;
    soss << sfs.rdbuf();
    u.source = soss.str();
    units.push_back(std::move(u));
  }

  if (units.empty()) {
    TP_THROW(RuntimeError,
             "Metal shader bundle manifest contains no shader entries: ",
             manifest_path);
  }

  id<MTLDevice> device = MPSDevice::getInstance()->device();
  if (!device) {
    TP_THROW(RuntimeError,
             "No Metal device available to compile shader bundle ",
             manifest_path);
  }

  std::vector<MTLLibrary_t> compiled(units.size(), nil);
  std::vector<std::string> errors(units.size());
  const auto* p_units = &units;
  auto* p_compiled = &compiled;
  auto* p_errors = &errors;

  dispatch_apply(
      units.size(),
      dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      ^(size_t i) {
        @autoreleasepool {
          const ShaderUnit& u = (*p_units)[i];
          MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
          opts.languageVersion = resolveMetalLanguageVersion(u.std_ver);
          NSString* ns_src =
              [[NSString alloc] initWithBytes:u.source.data()
                                       length:u.source.size()
                                     encoding:NSUTF8StringEncoding];
          NSError* err = nil;
          id<MTLLibrary> lib = [device newLibraryWithSource:ns_src
                                                    options:opts
                                                      error:&err];
          [ns_src release];
          [opts release];
          if (lib != nil) {
            (*p_compiled)[i] = lib;
          } else {
            (*p_errors)[i] =
                u.filename + " (std=" + u.std_ver + "): " +
                (err ? std::string([[err localizedDescription] UTF8String])
                     : std::string("unknown compilation error"));
          }
        }
      });

  std::string first_error;
  for (size_t i = 0; i < compiled.size(); ++i) {
    if (compiled[i] == nil) {
      if (first_error.empty()) {
        first_error = errors[i];
      }
    }
  }
  if (!first_error.empty()) {
    for (MTLLibrary_t lib : compiled) {
      if (lib != nil) {
        [lib release];
      }
    }
    std::fprintf(stderr,
                 "[TensorPlay MPS] Failed to compile Metal shader bundle (%s): %s\n",
                 manifest_path.c_str(),
                 first_error.c_str());
    TP_THROW(RuntimeError,
             "Failed to compile Metal shader bundle from ",
             manifest_path,
             ": ",
             first_error);
  }

  bundled_libraries_.reserve(compiled.size());
  for (MTLLibrary_t lib : compiled) {
    bundled_libraries_.push_back(lib);
    indexBundledLibrary(lib);
  }
}

MetalShaderLibrary::~MetalShaderLibrary() {
  std::lock_guard<std::mutex> lock(mutex_);
  @autoreleasepool {
    flushPipelineCacheLocked();
    releaseArchiveHandlesLocked();
    for (auto& kv : pipeline_cache_) {
      [kv.second.pso release];
    }
    pipeline_cache_.clear();
    for (MTLLibrary_t lib : registered_libraries_) {
      [lib release];
    }
    registered_libraries_.clear();
    if (m4_library_ != nil) {
      [m4_library_ release];
      m4_library_ = nil;
    }
    if (base_library_ != nil) {
      [base_library_ release];
      base_library_ = nil;
    }
    for (MTLLibrary_t lib : bundled_libraries_) {
      [lib release];
    }
    bundled_libraries_.clear();
    func_to_bundled_lib_.clear();
  }
}

void MetalShaderLibrary::releaseArchiveHandlesLocked() {
  if (mtl4_delta_archive_ != nil) {
    [mtl4_delta_archive_ release];
    mtl4_delta_archive_ = nil;
  }
  if (mtl4_archive_ != nil) {
    [mtl4_archive_ release];
    mtl4_archive_ = nil;
  }
  if (mtl4_compiler_ != nil) {
    [mtl4_compiler_ release];
    mtl4_compiler_ = nil;
  }
  if (mtl4_serializer_ != nil) {
    [mtl4_serializer_ release];
    mtl4_serializer_ = nil;
  }
  if (binary_archive_ != nil) {
    [binary_archive_ release];
    binary_archive_ = nil;
  }
  use_mtl4_cache_ = false;
}

void MetalShaderLibrary::enablePipelineCache(
    const std::string& cache_path_override) {
  std::lock_guard<std::mutex> lock(mutex_);
  @autoreleasepool {
    initPipelineCacheLocked(cache_path_override);
  }
}

void MetalShaderLibrary::initPipelineCacheLocked(
    const std::string& cache_path_override) {
  releaseArchiveHandlesLocked();
  disk_cache_enabled_ = false;
  archive_dirty_ = false;
  prev_archived_count_ = 0;
  mtl4_compiled_count_ = 0;

  bool disabled = false;
  const std::string resolved_path =
      resolvePipelineCachePath(cache_path_override, &disabled);
  if (disabled || resolved_path.empty()) {
    return;
  }

  id<MTLDevice> device = MPSDevice::getInstance()->device();
  if (!device) {
    return;
  }

  archive_path_ = resolved_path;
  delta_archive_path_ = archive_path_ + ".delta";
  stamp_path_ = archive_path_ + ".stamp";

  const std::string dev_name = MPSDevice::getInstance()->getName();
  const std::string base_stamp =
      "v1|dev=" + dev_name + "|src=" + source_fingerprint_;

  std::string disk_stamp_prefix;
  size_t disk_count = 0;
  const bool has_stamp =
      readStampFile(stamp_path_, &disk_stamp_prefix, &disk_count);

#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if ([device respondsToSelector:@selector(newCompilerWithDescriptor:error:)] &&
        [device respondsToSelector:@selector(newArchiveWithURL:error:)] &&
        [device respondsToSelector:@selector
                (newPipelineDataSetSerializerWithDescriptor:)]) {
      MTL4PipelineDataSetSerializerDescriptor* serDesc =
          [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
      serDesc.configuration =
          MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
      id<MTL4PipelineDataSetSerializer> serializer =
          [device newPipelineDataSetSerializerWithDescriptor:serDesc];
      [serDesc release];

      if (serializer != nil) {
        MTL4CompilerDescriptor* compDesc = [[MTL4CompilerDescriptor alloc] init];
        compDesc.pipelineDataSetSerializer = serializer;
        NSError* comp_err = nil;
        id<MTL4Compiler> compiler =
            [device newCompilerWithDescriptor:compDesc error:&comp_err];
        [compDesc release];

        if (compiler != nil) {
          mtl4_serializer_ = serializer;
          mtl4_compiler_ = compiler;
          use_mtl4_cache_ = true;
          disk_cache_enabled_ = true;
          expected_stamp_prefix_ = base_stamp + "|backend=mtl4";

          if (has_stamp && disk_stamp_prefix == expected_stamp_prefix_ &&
              access(archive_path_.c_str(), R_OK) == 0) {
            NSURL* archiveURL = [NSURL
                fileURLWithPath:[NSString
                                    stringWithUTF8String:archive_path_.c_str()]];
            NSError* load_err = nil;
            id<MTL4Archive> loaded =
                [device newArchiveWithURL:archiveURL error:&load_err];
            if (loaded != nil) {
              mtl4_archive_ = loaded;
              prev_archived_count_ = disk_count;
            }
            if (access(delta_archive_path_.c_str(), R_OK) == 0) {
              NSURL* deltaURL = [NSURL
                  fileURLWithPath:[NSString stringWithUTF8String:
                                                delta_archive_path_.c_str()]];
              NSError* delta_err = nil;
              id<MTL4Archive> loaded_delta =
                  [device newArchiveWithURL:deltaURL error:&delta_err];
              if (loaded_delta != nil) {
                mtl4_delta_archive_ = loaded_delta;
              }
            }
          }
          return;
        }
        [serializer release];
      }
    }
  }
#endif

  // Metal 3.2 MTLBinaryArchive fallback (supports incremental read-modify-write).
  expected_stamp_prefix_ = base_stamp + "|backend=binarchive";
  if (has_stamp && disk_stamp_prefix == expected_stamp_prefix_ &&
      access(archive_path_.c_str(), R_OK) == 0) {
    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    desc.url = [NSURL
        fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
    NSError* load_err = nil;
    binary_archive_ =
        [device newBinaryArchiveWithDescriptor:desc error:&load_err];
    [desc release];
  }

  if (binary_archive_ == nil) {
    // Missing, stale, or corrupt archive on disk: start fresh without failing.
    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    desc.url = nil;
    NSError* create_err = nil;
    binary_archive_ =
        [device newBinaryArchiveWithDescriptor:desc error:&create_err];
    [desc release];
  }

  disk_cache_enabled_ = (binary_archive_ != nil);
}

void MetalShaderLibrary::flushPipelineCache() {
  std::lock_guard<std::mutex> lock(mutex_);
  @autoreleasepool {
    flushPipelineCacheLocked();
  }
}

void MetalShaderLibrary::flushPipelineCacheLocked() {
  if (!disk_cache_enabled_ || !archive_dirty_ || archive_path_.empty()) {
    return;
  }
  if (!ensureParentDirectory(archive_path_)) {
    return;
  }

  const std::string pid_suffix =
      ".tmp." + std::to_string(static_cast<long>(getpid()));

#if defined(__MAC_26_0)
  if (@available(macOS 26.0, *)) {
    if (use_mtl4_cache_ && mtl4_serializer_ != nil) {
      // Preserve a larger existing base archive on short runs by writing a
      // secondary delta archive; promote to the primary archive once this
      // process has captured at least as many pipelines as the previous base.
      const bool write_primary = (mtl4_archive_ == nil) ||
                                 (mtl4_compiled_count_ >= prev_archived_count_);
      const std::string& target_path =
          write_primary ? archive_path_ : delta_archive_path_;
      const std::string tmp_path = target_path + pid_suffix;
      NSURL* tmpURL = [NSURL
          fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
      NSError* ser_err = nil;
      id<MTL4PipelineDataSetSerializer> serializer =
          (id<MTL4PipelineDataSetSerializer>)mtl4_serializer_;
      const BOOL ok = [serializer serializeAsArchiveAndFlushToURL:tmpURL
                                                            error:&ser_err];
      if (ok && std::rename(tmp_path.c_str(), target_path.c_str()) == 0) {
        if (write_primary) {
          prev_archived_count_ = mtl4_compiled_count_;
          std::remove(delta_archive_path_.c_str());
          writeStampFileAtomic(
              stamp_path_, expected_stamp_prefix_, prev_archived_count_);
        }
        archive_dirty_ = false;
      } else {
        std::remove(tmp_path.c_str());
      }
      return;
    }
  }
#endif

  if (binary_archive_ != nil) {
    const std::string tmp_path = archive_path_ + pid_suffix;
    NSURL* tmpURL = [NSURL
        fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
    NSError* ser_err = nil;
    const BOOL ok = [binary_archive_ serializeToURL:tmpURL error:&ser_err];
    if (ok && std::rename(tmp_path.c_str(), archive_path_.c_str()) == 0) {
      size_t bundled_count = 0;
      for (const auto& kv : pipeline_cache_) {
        if (!kv.second.from_registered) {
          ++bundled_count;
        }
      }
      writeStampFileAtomic(stamp_path_, expected_stamp_prefix_, bundled_count);
      archive_dirty_ = false;
    } else {
      std::remove(tmp_path.c_str());
    }
  }
}

bool MetalShaderLibrary::isPipelineCacheEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return disk_cache_enabled_;
}

std::string MetalShaderLibrary::pipelineCachePath() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return archive_path_;
}

MTLFunction_t MetalShaderLibrary::findFunctionLocked(
    const std::string& fname,
    MTLFunctionConstantValues* constants,
    NSError** error_out,
    bool* from_registered_out,
    MTLLibrary_t* owner_lib_out) const {
  if (from_registered_out) {
    *from_registered_out = false;
  }
  if (owner_lib_out) {
    *owner_lib_out = nil;
  }
  NSString* ns_name = [NSString stringWithUTF8String:fname.c_str()];
  auto lookup_in = [&](MTLLibrary_t lib) -> MTLFunction_t {
    if (!lib) {
      return nil;
    }
    if (error_out) {
      *error_out = nil;
    }
    if (constants != nil) {
      return [lib newFunctionWithName:ns_name
                       constantValues:constants
                                error:error_out];
    }
    return [lib newFunctionWithName:ns_name];
  };

  auto it_map = func_to_bundled_lib_.find(fname);
  if (it_map != func_to_bundled_lib_.end()) {
    MTLLibrary_t primary = it_map->second;
    if (MTLFunction_t func = lookup_in(primary)) {
      if (owner_lib_out) {
        *owner_lib_out = primary;
      }
      return func;
    }
    if (primary == m4_library_ && base_library_ != nil) {
      if (MTLFunction_t func = lookup_in(base_library_)) {
        if (owner_lib_out) {
          *owner_lib_out = base_library_;
        }
        return func;
      }
    }
  } else if (func_to_bundled_lib_.empty()) {
    if (m4_library_ != nil) {
      if (MTLFunction_t func = lookup_in(m4_library_)) {
        if (owner_lib_out) {
          *owner_lib_out = m4_library_;
        }
        return func;
      }
    }
    if (base_library_ != nil) {
      if (MTLFunction_t func = lookup_in(base_library_)) {
        if (owner_lib_out) {
          *owner_lib_out = base_library_;
        }
        return func;
      }
    }
    for (MTLLibrary_t lib : bundled_libraries_) {
      if (MTLFunction_t func = lookup_in(lib)) {
        if (owner_lib_out) {
          *owner_lib_out = lib;
        }
        return func;
      }
    }
  }

  for (auto it = registered_libraries_.rbegin();
       it != registered_libraries_.rend();
       ++it) {
    if (MTLFunction_t func = lookup_in(*it)) {
      if (from_registered_out) {
        *from_registered_out = true;
      }
      if (owner_lib_out) {
        *owner_lib_out = *it;
      }
      return func;
    }
  }
  return nil;
}

MTLComputePipelineState_t MetalShaderLibrary::compilePipelineLocked(
    const std::string& fname,
    MTLFunction_t func,
    MTLLibrary_t owner_lib,
    MTLFunctionConstantValues* constants,
    bool from_registered,
    NSError** error_out) {
  id<MTLDevice> device = [func device];
  MTLComputePipelineState_t cpl = nil;

  // Only cache bundled library pipelines in the persistent disk archive;
  // runtime-compiled user/codegen libraries are ephemeral per process.
  if (!from_registered && disk_cache_enabled_) {
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
      if (use_mtl4_cache_ && mtl4_compiler_ != nil && owner_lib != nil) {
        NSString* ns_name = [NSString stringWithUTF8String:fname.c_str()];
        MTL4LibraryFunctionDescriptor* libFuncDesc =
            [[MTL4LibraryFunctionDescriptor alloc] init];
        libFuncDesc.library = owner_lib;
        libFuncDesc.name = ns_name;

        MTL4ComputePipelineDescriptor* pipeDesc =
            [[MTL4ComputePipelineDescriptor alloc] init];
        if (constants != nil) {
          MTL4SpecializedFunctionDescriptor* specDesc =
              [[MTL4SpecializedFunctionDescriptor alloc] init];
          specDesc.functionDescriptor = libFuncDesc;
          specDesc.constantValues = constants;
          pipeDesc.computeFunctionDescriptor = specDesc;
          [specDesc release];
        } else {
          pipeDesc.computeFunctionDescriptor = libFuncDesc;
        }
        [libFuncDesc release];

        MTL4CompilerTaskOptions* taskOpts = nil;
        NSMutableArray* lookupArchives = nil;
        if (mtl4_archive_ != nil || mtl4_delta_archive_ != nil) {
          lookupArchives = [[NSMutableArray alloc] initWithCapacity:2];
          if (mtl4_archive_ != nil) {
            [lookupArchives addObject:mtl4_archive_];
          }
          if (mtl4_delta_archive_ != nil) {
            [lookupArchives addObject:mtl4_delta_archive_];
          }
          taskOpts = [[MTL4CompilerTaskOptions alloc] init];
          taskOpts.lookupArchives = lookupArchives;
        }

        NSError* mtl4_err = nil;
        id<MTL4Compiler> compiler = (id<MTL4Compiler>)mtl4_compiler_;
        cpl = [compiler newComputePipelineStateWithDescriptor:pipeDesc
                                          compilerTaskOptions:taskOpts
                                                        error:&mtl4_err];
        [taskOpts release];
        [lookupArchives release];
        [pipeDesc release];

        if (cpl != nil) {
          ++mtl4_compiled_count_;
          archive_dirty_ = true;
          return cpl;
        }
      }
    }
#endif

    if (binary_archive_ != nil) {
      MTLComputePipelineDescriptor* desc =
          [[MTLComputePipelineDescriptor alloc] init];
      desc.computeFunction = func;
      desc.binaryArchives = @[ binary_archive_ ];

      // Fast archive lookup first to avoid redundant re-serialization on hits.
      NSError* miss_err = nil;
      cpl = [device
          newComputePipelineStateWithDescriptor:desc
                                        options:
                                            MTLPipelineOptionFailOnBinaryArchiveMiss
                                     reflection:nil
                                          error:&miss_err];
      if (cpl == nil) {
        cpl = [device newComputePipelineStateWithDescriptor:desc
                                                    options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:error_out];
        if (cpl != nil) {
          NSError* add_err = nil;
          if ([binary_archive_ addComputePipelineFunctionsWithDescriptor:desc
                                                                   error:&add_err]) {
            archive_dirty_ = true;
          }
        }
      }
      [desc release];
      if (cpl != nil) {
        return cpl;
      }
    }
  }

  return [device newComputePipelineStateWithFunction:func error:error_out];
}

MTLComputePipelineState_t MetalShaderLibrary::getPipelineStateForFunc(
    const std::string& fname) {
  return getPipelineStateForFunc(fname, nil, fname);
}

MTLComputePipelineState_t MetalShaderLibrary::getPipelineStateForFunc(
    const std::string& fname,
    MTLFunctionConstantValues* constants,
    const std::string& cache_key) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = pipeline_cache_.find(cache_key);
  if (it != pipeline_cache_.end()) {
    return it->second.pso;
  }
  NSError* error = nil;
  bool from_registered = false;
  MTLLibrary_t owner_lib = nil;
  MTLFunction_t func =
      findFunctionLocked(fname, constants, &error, &from_registered, &owner_lib);
  if (!func) {
    TP_THROW(
        RuntimeError,
        "Metal shader function not found: ",
        fname,
        error ? std::string(" (") + [[error localizedDescription] UTF8String] + ")"
              : "");
  }
  MTLComputePipelineState_t cpl = compilePipelineLocked(
      fname, func, owner_lib, constants, from_registered, &error);
  [func release];
  if (!cpl) {
    TP_THROW(RuntimeError,
             "Failed to create compute pipeline state for ",
             fname,
             ": ",
             error ? [[error localizedDescription] UTF8String]
                    : "unknown error");
  }
  pipeline_cache_.emplace(cache_key, CachedPipeline{cpl, from_registered});
  return cpl;
}

MTLComputePipelineState_t MetalShaderLibrary::getPipelineStateForFunc(
    const std::string& fname,
    const FunctionConstantSpec& constants) {
  if (constants.empty()) {
    return getPipelineStateForFunc(fname);
  }
  const std::string key = constants.cacheKey(fname);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = pipeline_cache_.find(key);
    if (it != pipeline_cache_.end()) {
      return it->second.pso;
    }
  }
  MTLFunctionConstantValues* values = constants.build();
  MTLComputePipelineState_t pso = nil;
  try {
    pso = getPipelineStateForFunc(fname, values, key);
  } catch (...) {
    [values release];
    throw;
  }
  [values release];
  return pso;
}

MTLFunction_t MetalShaderLibrary::getFunction(const std::string& fname) {
  std::lock_guard<std::mutex> lock(mutex_);
  MTLFunction_t func = findFunctionLocked(fname, nil, nullptr);
  if (!func) {
    TP_THROW(RuntimeError, "Metal shader function not found: ", fname);
  }
  return func;
}

bool MetalShaderLibrary::hasFunction(const std::string& fname) {
  std::lock_guard<std::mutex> lock(mutex_);
  MTLFunction_t func = findFunctionLocked(fname, nil, nullptr);
  if (func) {
    [func release];
    return true;
  }
  return false;
}

void MetalShaderLibrary::registerLibrary(MTLLibrary_t library) {
  if (!library) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  registered_libraries_.push_back([library retain]);
}

void MetalShaderLibrary::clearRegisteredLibraries() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = pipeline_cache_.begin(); it != pipeline_cache_.end();) {
    if (it->second.from_registered) {
      [it->second.pso release];
      it = pipeline_cache_.erase(it);
    } else {
      ++it;
    }
  }
  for (MTLLibrary_t lib : registered_libraries_) {
    [lib release];
  }
  registered_libraries_.clear();
}

MetalShaderLibrary& MetalShaderLibrary::getBundledLibrary() {
  static std::unique_ptr<MetalShaderLibrary> lib(createBundledLibrary());
  return *lib;
}

} // namespace mps
} // namespace tensorplay
