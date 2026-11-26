// assay · selftest.cpp - placeholder while the core is brought up against the real files; the real
// selftest replaces this file before v0.1.0.
#include <cstdio>

#include "dequant.h"
#include "os.h"
#include "util.h"

namespace assay {

bool quick_health(std::string& detail) {
    const bool sha_ok = sha256_hex(std::string_view("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    detail = sha_ok ? "sha256 answers" : "sha256 is wrong";
    return sha_ok;
}

int run_selftest(const std::string&, bool) {
    printf("assay %s --selftest: not written yet\n", kVersion);
    return kExitSelftest;
}

}  // namespace assay
