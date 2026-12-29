#pragma once
// Study switches: small files /dev/shm/nc422_* that change how a running engine works. They are looked at only when the engine was started with NC422_STUDY=1 (shown in the status as "study"); otherwise nobody can change it from outside.
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
inline bool study_on() { static const bool v = [] { const char* e = std::getenv("NC422_STUDY"); return e && e[0] == '1' && !e[1]; }(); return v; }
inline FILE* study_open(const char* path, const char* how) { return study_on() ? std::fopen(path, how) : nullptr; }
inline int study_access(const char* path, int what) { return study_on() ? ::access(path, what) : -1; }
