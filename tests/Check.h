#pragma once

#include <cstdio>

// Tiny test helper: prints PASS/FAIL with a number, counts failures.
// A test's main() ends with `return testResult();`.

inline int& testFailures()
{
    static int failures = 0;
    return failures;
}

inline void check(bool ok, const char* what, double value)
{
    std::printf("[%s] %-50s %.3e\n", ok ? "PASS" : "FAIL", what, value);
    if (!ok)
        ++testFailures();
}

inline int testResult()
{
    return testFailures() == 0 ? 0 : 1;
}
