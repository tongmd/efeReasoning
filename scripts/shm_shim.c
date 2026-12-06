#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
// Redirect POSIX shm to a disk-backed dir (container /dev/shm is 64M).
// mmap MAP_SHARED on a regular file == file-backed shared memory.
// Override the target dir at compile time: gcc -DSHM_DIR='"/path/to/bigshm"' ...
#ifndef SHM_DIR
#define SHM_DIR "/tmp/bigshm"
#endif
static void mkpath(char *dst, size_t n, const char *name) {
    while (*name == 47) name++;
    snprintf(dst, n, SHM_DIR "/%s", name);
    for (char *p = dst + sizeof(SHM_DIR); *p; p++) if (*p == 47) *p = 95;
}
int shm_open(const char *name, int oflag, mode_t mode) {
    char path[512]; mkpath(path, sizeof path, name);
    return open(path, oflag | O_CLOEXEC, mode);
}
int shm_unlink(const char *name) {
    char path[512]; mkpath(path, sizeof path, name);
    return unlink(path);
}
