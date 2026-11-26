// assay · os.h - the operating-system layer: read-only memory maps, small file I/O, directory listing,
// SHA-256 (Windows CNG), child processes for the selftest. os.cpp is the only file that includes windows.h.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace assay {

// A whole file mapped read-only. Model files are 6 to 20 GB: nothing here ever reads one into memory,
// the pages come in as they are touched and the OS may drop them again at any time.
class MapFile {
public:
    static std::shared_ptr<MapFile> open(const std::string& path);  // throws Fail E_OPEN
    ~MapFile();
    MapFile(const MapFile&) = delete;
    MapFile& operator=(const MapFile&) = delete;

    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }
    // Advisory: bring [off, off+len) in with large reads before it is touched (PrefetchVirtualMemory).
    // Matters on slow or remote file systems (the WSL share), where one fault is one round trip.
    void prefetch(uint64_t off, uint64_t len) const;
    // Advisory: this process is done with [off, off+len). The pages leave its working set (they stay in the
    // file cache while memory is free), so reading 20 GB of model through a mapping never holds 20 GB.
    void release(uint64_t off, uint64_t len) const;

private:
    MapFile() = default;
    std::string path_;
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    void* file_ = nullptr;
    void* mapping_ = nullptr;
};

// Paths are UTF-8; both slashes are accepted.
bool path_is_dir(const std::string& path);
bool path_is_file(const std::string& path);
std::string path_join(const std::string& dir, const std::string& name);
std::string path_dir(const std::string& path);    // "" when the path has no directory part
std::string path_base(const std::string& path);
std::string path_slashes(std::string path);       // backslashes to forward slashes, for display and receipts
std::vector<std::string> list_dir(const std::string& dir);                // file names, sorted; throws Fail
std::string read_text_file(const std::string& path, uint64_t max_bytes);  // throws Fail
void write_file(const std::string& path, const void* data, size_t n);     // selftest only; throws Fail
bool make_dir(const std::string& path);                                   // parents too
void remove_tree(const std::string& path);                                // selftest cleanup, best effort
std::string exe_path();
std::string exe_dir();
uint32_t process_id();
int hardware_threads();
uint64_t peak_memory_bytes();  // the largest working set this process has had so far

// Runs `exe` with `args`, waits, returns its exit code (-1 if it could not start). The child's stdout goes to
// `stdout_file` when that is not empty, otherwise nowhere; stderr goes nowhere.
int run_child(const std::string& exe, const std::vector<std::string>& args, const std::string& stdout_file);

class Sha256 {
public:
    Sha256();
    ~Sha256();
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    void update(const void* p, size_t n);
    std::string hex();  // finishes the hash; call once
private:
    void* alg_ = nullptr;
    void* hash_ = nullptr;
};
std::string sha256_hex(const void* p, size_t n);
inline std::string sha256_hex(std::string_view s) { return sha256_hex(s.data(), s.size()); }

void install_crash_handlers();  // a failed read through a mapping ends the process with a message and exit 2
void binary_stdio();            // stdout/stderr write LF, never CRLF
std::vector<std::string> utf8_args(int argc, wchar_t** argv);

}  // namespace assay
