set(CTEST_PROJECT_NAME "VecCore")
set(CTEST_DROP_SITE_CDASH TRUE)
set(CTEST_NIGHTLY_START_TIME "00:00:00 UTC")
set(CTEST_SUBMIT_URL https://my.cdash.org/submit.php?project=VecCore)

# GCC 14.3 to 15 warns for each file when the options contain -mavx10.1, also
# when -march=native adds it on a CPU with AVX10.1. No option of GCC turns off
# this warning, and GCC 16 removes it, thus ignore it.
list(APPEND CTEST_CUSTOM_WARNING_EXCEPTION "mavx10.1.* is aliased to 512 bit")
