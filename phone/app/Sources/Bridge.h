// What the app calls of phone/check.c.
#include <stddef.h>
#include <stdint.h>

int64_t whole_check(const char *path, const int *threads, int counts, char *out, size_t room);

// What the device calls of the engine's core.
#include "../../device/Whole.h"
