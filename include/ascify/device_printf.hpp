#pragma once
#include <utils/debug/asc_printf.h>

namespace ascify {
// CUDA reports the number of arguments consumed by device printf.
// CANN sends the formatted record through the SIMT FIFO and returns void.
template <typename... Args>
__SIMT_DEVICE_FUNCTIONS_DECL__ inline int devicePrintf(const char *format, Args... args) {
  static_assert(sizeof...(Args) <= 32, "CUDA device printf accepts at most 32 arguments");
  if (!format) return -1;
  __asc_simt_vf::printf(format, args...);
  // The native formatter returns void. CUDA counts consumed arguments
  // (including '*' widths/precisions), ignoring surplus arguments and %%.
  unsigned consumed = 0;
  for (const char *p = format; *p && consumed < sizeof...(Args); ++p) {
    if (*p != '%') continue;
    if (*++p == '%') continue;
    while (*p && (*p == '-' || *p == '+' || *p == ' ' || *p == '#' ||
           *p == '.' || (*p >= '0' && *p <= '9') || *p == 'h' || *p == 'l' ||
           *p == 'z' || *p == 't' || *p == 'j' || *p == 'L' || *p == '*')) {
      if (*p++ == '*') ++consumed;
    }
    if (!*p) break;
    ++consumed;
  }
  return static_cast<int>(consumed < sizeof...(Args) ? consumed : sizeof...(Args));
}
}  // namespace ascify
