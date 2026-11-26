// assay · os.cpp - the operating-system layer (Windows). Everything else in the tool is plain std C++.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>

#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#include <psapi.h>

#include <algorithm>
#include <thread>

#include "os.h"
#include "util.h"

namespace assay {

// ======================================================================
// text and paths
// ======================================================================
static std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)std::max(n, 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string narrow(const wchar_t* w, size_t len) {
    if (len == 0) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, (int)len, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w, (int)len, s.data(), n, nullptr, nullptr);
    return s;
}
static std::wstring wpath(const std::string& p) {
    std::wstring w = widen(p);
    for (auto& c : w)
        if (c == L'/') c = L'\\';
    return w;
}

static std::string win_error(DWORD code) {
    wchar_t buf[512];
    DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, buf, 512, nullptr);
    while (n > 0 && (buf[n - 1] == L'\r' || buf[n - 1] == L'\n' || buf[n - 1] == L' ' || buf[n - 1] == L'.')) --n;
    std::string s = narrow(buf, n);
    if (s.empty()) s = "Windows error";
    return s + ssprintf(" (error %lu)", (unsigned long)code);
}

std::string path_slashes(std::string p) {
    for (auto& c : p)
        if (c == '\\') c = '/';
    return p;
}
bool path_is_dir(const std::string& path) {
    const DWORD a = GetFileAttributesW(wpath(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}
bool path_is_file(const std::string& path) {
    const DWORD a = GetFileAttributesW(wpath(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) == 0;
}
std::string path_join(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + name : dir + "/" + name;
}
std::string path_dir(const std::string& path) {
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? std::string() : path.substr(0, p);
}
std::string path_base(const std::string& path) {
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

std::vector<std::string> list_dir(const std::string& dir) {
    std::vector<std::string> out;
    WIN32_FIND_DATAW fd;
    const HANDLE h = FindFirstFileW((wpath(dir) + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) throw Fail("E_OPEN", "cannot list " + path_slashes(dir) + ": " + win_error(GetLastError()));
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) out.push_back(narrow(fd.cFileName, wcslen(fd.cFileName)));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end());
    return out;
}

// ======================================================================
// MapFile
// ======================================================================
std::shared_ptr<MapFile> MapFile::open(const std::string& path) {
    std::shared_ptr<MapFile> f(new MapFile());
    f->path_ = path;
    const HANDLE h = CreateFileW(wpath(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw Fail("E_OPEN", "cannot open " + path_slashes(path) + ": " + win_error(GetLastError()));
    f->file_ = h;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) throw Fail("E_OPEN", "cannot size " + path_slashes(path) + ": " + win_error(GetLastError()));
    f->size_ = (uint64_t)sz.QuadPart;
    if (f->size_ == 0) return f;  // an empty file cannot be mapped; data() stays null
    const HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) throw Fail("E_OPEN", "cannot map " + path_slashes(path) + ": " + win_error(GetLastError()));
    f->mapping_ = m;
    const void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!v) throw Fail("E_OPEN", "cannot map " + path_slashes(path) + ": " + win_error(GetLastError()));
    f->data_ = (const uint8_t*)v;
    return f;
}

MapFile::~MapFile() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
}

void MapFile::prefetch(uint64_t off, uint64_t len) const {
    if (!data_ || off >= size_ || len == 0) return;
    len = std::min(len, size_ - off);
    WIN32_MEMORY_RANGE_ENTRY e;
    e.VirtualAddress = (PVOID)(data_ + off);
    e.NumberOfBytes = (SIZE_T)len;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);  // advisory: a refusal changes speed, never results
}

void MapFile::release(uint64_t off, uint64_t len) const {
    if (!data_ || off >= size_ || len == 0) return;
    len = std::min(len, size_ - off);
    const uint64_t page = 4096;  // whole pages inside the range only: a page shared with a neighbour stays
    const uint64_t a = (off + page - 1) / page * page, b = (off + len) / page * page;
    // VirtualUnlock on pages that were never locked does one thing: it removes them from the working set.
    if (b > a) VirtualUnlock((LPVOID)(data_ + a), (SIZE_T)(b - a));
}

// ======================================================================
// small files, directories
// ======================================================================
std::string read_text_file(const std::string& path, uint64_t max_bytes) {
    const HANDLE h = CreateFileW(wpath(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw Fail("E_OPEN", "cannot open " + path_slashes(path) + ": " + win_error(GetLastError()));
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || (uint64_t)sz.QuadPart > max_bytes) {
        CloseHandle(h);
        throw Fail("E_OPEN", path_slashes(path) + " is larger than " + with_commas(max_bytes) + " bytes; not read");
    }
    std::string s((size_t)sz.QuadPart, '\0');
    size_t done = 0;
    while (done < s.size()) {
        DWORD got = 0;
        const DWORD want = (DWORD)std::min<size_t>(s.size() - done, 1u << 20);
        if (!ReadFile(h, s.data() + done, want, &got, nullptr) || got == 0) {
            const DWORD e = GetLastError();
            CloseHandle(h);
            throw Fail("E_IO", "cannot read " + path_slashes(path) + ": " + win_error(e));
        }
        done += got;
    }
    CloseHandle(h);
    return s;
}

void write_file(const std::string& path, const void* data, size_t n) {
    const HANDLE h = CreateFileW(wpath(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw Fail("E_OPEN", "cannot create " + path_slashes(path) + ": " + win_error(GetLastError()));
    const char* p = (const char*)data;
    size_t done = 0;
    while (done < n) {
        DWORD put = 0;
        const DWORD want = (DWORD)std::min<size_t>(n - done, 1u << 24);
        if (!WriteFile(h, p + done, want, &put, nullptr) || put == 0) {
            const DWORD e = GetLastError();
            CloseHandle(h);
            throw Fail("E_IO", "cannot write " + path_slashes(path) + ": " + win_error(e));
        }
        done += put;
    }
    CloseHandle(h);
}

bool make_dir(const std::string& path) {
    const std::wstring w = wpath(path);
    for (size_t i = 0; i <= w.size(); ++i) {
        if (i != w.size() && w[i] != L'\\') continue;
        if (i == 0 || w[i - 1] == L':' || w[i - 1] == L'\\') continue;  // "C:\", leading or doubled separators
        CreateDirectoryW(w.substr(0, i).c_str(), nullptr);              // "already exists" is fine
    }
    return path_is_dir(path);
}

static void remove_tree_inner(const std::wstring& w) {
    WIN32_FIND_DATAW fd;
    const HANDLE h = FindFirstFileW((w + L"\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            const std::wstring name = fd.cFileName;
            if (name == L"." || name == L"..") continue;
            const std::wstring full = w + L"\\" + name;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;  // never follow a link out of the tree
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) remove_tree_inner(full);
            else DeleteFileW(full.c_str());
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(w.c_str());
}

// Deletes a directory tree. Guarded: it only ever runs on a folder the selftest made (named selftest-...),
// so a wrong path here can never eat anything else.
void remove_tree(const std::string& path) {
    if (!starts_with(path_base(path), "selftest-") || !path_is_dir(path)) return;
    remove_tree_inner(wpath(path));
}

std::string exe_path() {
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 4096);
    return narrow(buf, n);
}
std::string exe_dir() { return path_dir(exe_path()); }
uint32_t process_id() { return (uint32_t)GetCurrentProcessId(); }
int hardware_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n ? (int)n : 1;
}
uint64_t peak_memory_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof pmc;
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? (uint64_t)pmc.PeakWorkingSetSize : 0;
}

// ======================================================================
// child process (the selftest checks gate's exit codes as a build script would see them)
// ======================================================================
static std::wstring quote_arg(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) return a;
    std::wstring q = L"\"";
    for (size_t i = 0;; ++i) {
        size_t bs = 0;
        while (i < a.size() && a[i] == L'\\') { ++i; ++bs; }
        if (i == a.size()) { q.append(bs * 2, L'\\'); break; }
        if (a[i] == L'"') { q.append(bs * 2 + 1, L'\\'); q += L'"'; }
        else { q.append(bs, L'\\'); q += a[i]; }
    }
    q += L'"';
    return q;
}

int run_child(const std::string& exe, const std::vector<std::string>& args, const std::string& stdout_file) {
    std::wstring cmd = quote_arg(wpath(exe));
    for (const auto& a : args) cmd += L" " + quote_arg(widen(a));
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    const HANDLE nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE out = nul;
    if (!stdout_file.empty())
        out = CreateFileW(wpath(stdout_file).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (nul == INVALID_HANDLE_VALUE || out == INVALID_HANDLE_VALUE) {
        if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        return -1;
    }
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = out;
    si.hStdError = nul;
    PROCESS_INFORMATION pi{};
    int rc = -1;
    if (CreateProcessW(wpath(exe).c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 0;
        if (GetExitCodeProcess(pi.hProcess, &code)) rc = (int)code;
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    }
    if (out != nul) CloseHandle(out);
    CloseHandle(nul);
    return rc;
}

// ======================================================================
// SHA-256 through CNG (bcrypt.dll): an operating-system API, and it uses the CPU's SHA instructions.
// ======================================================================
Sha256::Sha256() {
    BCRYPT_ALG_HANDLE alg = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) throw Fail("E_INTERNAL", "SHA-256 is not available (CNG)");
    alg_ = alg;
    BCRYPT_HASH_HANDLE h = nullptr;
    if (BCryptCreateHash(alg, &h, nullptr, 0, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        alg_ = nullptr;
        throw Fail("E_INTERNAL", "SHA-256 could not start (CNG)");
    }
    hash_ = h;
}
Sha256::~Sha256() {
    if (hash_) BCryptDestroyHash((BCRYPT_HASH_HANDLE)hash_);
    if (alg_) BCryptCloseAlgorithmProvider((BCRYPT_ALG_HANDLE)alg_, 0);
}
void Sha256::update(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    while (n > 0) {
        const ULONG take = (ULONG)std::min<size_t>(n, 1u << 30);
        if (BCryptHashData((BCRYPT_HASH_HANDLE)hash_, (PUCHAR)b, take, 0) != 0) throw Fail("E_INTERNAL", "SHA-256 failed (CNG)");
        b += take;
        n -= take;
    }
}
std::string Sha256::hex() {
    uint8_t out[32];
    if (BCryptFinishHash((BCRYPT_HASH_HANDLE)hash_, out, 32, 0) != 0) throw Fail("E_INTERNAL", "SHA-256 failed (CNG)");
    return to_hex(out, 32);
}
std::string sha256_hex(const void* p, size_t n) {
    Sha256 h;
    h.update(p, n);
    return h.hex();
}

// ======================================================================
// process setup
// ======================================================================
static LONG WINAPI on_exception(EXCEPTION_POINTERS* ep) {
    if (ep && ep->ExceptionRecord && ep->ExceptionRecord->ExceptionCode == EXCEPTION_IN_PAGE_ERROR) {
        static const char msg[] =
            "assay: a read through a memory-mapped file failed (the file shrank, or its drive or share went away)\n";
        DWORD w = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), msg, (DWORD)(sizeof msg - 1), &w, nullptr);
        TerminateProcess(GetCurrentProcess(), (UINT)kExitError);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

void install_crash_handlers() {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    AddVectoredExceptionHandler(1, on_exception);
}

void binary_stdio() {
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
}

std::vector<std::string> utf8_args(int argc, wchar_t** argv) {
    std::vector<std::string> out;
    for (int i = 0; i < argc; ++i) out.push_back(narrow(argv[i], wcslen(argv[i])));
    return out;
}

}  // namespace assay
